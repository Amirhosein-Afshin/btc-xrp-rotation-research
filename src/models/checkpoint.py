"""Saving that survives a crash, and a store of finished trials."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import BrokenExecutor
from pathlib import Path
from typing import Any, BinaryIO


def atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write to a temporary file and rename it, so `path` is always either old or complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, content: dict[str, Any]) -> None:
    import torch  # imported late, see src/models/tabular.py

    atomic_write(path, lambda handle: torch.save(content, handle))


def load_checkpoint(path: Path, identity: str) -> dict[str, Any] | None:
    """Return the saved state, or None if there is none or it belongs to a different task."""
    import torch

    if not path.exists():
        return None
    content = torch.load(path, map_location="cpu", weights_only=True)
    return content if content["identity"] == identity else None


def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


class TrialStore:
    """One JSON file per finished piece of work. A restarted run skips what is already there."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path(self, key: dict[str, Any]) -> Path:
        return self.directory / f"{fingerprint(key)}.json"

    def get(self, key: dict[str, Any]) -> dict[str, Any] | None:
        path = self.path(key)
        return json.loads(path.read_text(encoding="utf-8"))["result"] if path.exists() else None

    def put(self, key: dict[str, Any], result: dict[str, Any]) -> None:
        text = json.dumps({"key": key, "result": result}, indent=1, default=str)
        atomic_write(self.path(key), lambda handle: handle.write(text.encode()))

    def run(self, key: dict[str, Any], work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Return the stored result, or do the work once.

        Failures of the model are stored as failed trials. Failures of the computer, such as a killed
        worker or a lack of memory, are raised, so that a restart tries the same work again.
        """
        if (done := self.get(key)) is not None:
            return done
        try:
            result = {"status": "complete"} | work()
        except (ArithmeticError, ValueError, RuntimeError) as error:
            if isinstance(error, BrokenExecutor) or "out of memory" in str(error).lower():
                raise
            result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        self.put(key, result)
        return result
