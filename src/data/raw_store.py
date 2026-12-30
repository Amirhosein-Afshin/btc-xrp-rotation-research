"""Write-once storage for downloaded files, with a catalogue of where each one came from."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests

from src.utils.run_context import utc_now

RETRY_STATUS = {429, 500, 502, 503, 504}


class RawFileConflict(RuntimeError):
    """A raw file would be replaced by different content, or no longer matches its record."""


class Fetcher:
    """HTTP GET with retries. One session per thread, because sessions are not thread-safe."""

    def __init__(self, timeout: float, max_retries: int, backoff: float) -> None:
        self.timeout, self.max_retries, self.backoff = timeout, max_retries, backoff
        self._local = threading.local()

    def get(self, url: str, params: dict[str, Any] | None = None) -> bytes:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers["User-Agent"] = "Mozilla/5.0 (research data client)"
        for attempt in range(self.max_retries + 1):
            try:
                response = self._local.session.get(url, params=params, timeout=self.timeout)
                if response.status_code not in RETRY_STATUS:
                    response.raise_for_status()
                    return response.content
                error: Exception = requests.HTTPError(f"{response.status_code} for {url}")
            except (requests.ConnectionError, requests.Timeout) as exc:
                error = exc
            if attempt < self.max_retries:
                time.sleep(self.backoff * 2**attempt)
        raise error


class RawStore:
    def __init__(self, root: Path, raw_dir: str, metadata_dir: str) -> None:
        self.root = root
        self.raw = root / raw_dir
        self.catalogue = root / metadata_dir / "raw_files.jsonl"
        self.catalogue.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.records: dict[str, dict[str, Any]] = {}
        if self.catalogue.exists():
            for line in self.catalogue.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.records[record["path"]] = record

    def path(self, relative: str) -> Path:
        return self.raw / relative

    def has(self, relative: str) -> bool:
        """True if the file is stored, after checking that it still matches its record."""
        record, path = self.records.get(relative), self.path(relative)
        if record is None:
            return False  # an unrecorded file is compared with a fresh download in save()
        if not path.exists():
            raise RawFileConflict(f"{relative} is in the catalogue but missing on disk")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise RawFileConflict(f"{relative} no longer matches its recorded checksum")
        return True

    def save(self, relative: str, content: bytes, **details: Any) -> None:
        digest = hashlib.sha256(content).hexdigest()
        path = self.path(relative)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RawFileConflict(f"{relative} already exists with different content")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            partial.write_bytes(content)
            partial.chmod(0o444)
            os.replace(partial, path)
        record = {
            "path": relative,
            "sha256": digest,
            "bytes": len(content),
            "retrieved_at_utc": utc_now(),
            **details,
        }
        with self._lock:
            self.records[relative] = record
            with self.catalogue.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
