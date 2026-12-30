"""Per-run identity, directories, logging, seeds and provenance."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import random
import re
import secrets
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id(phase: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"p{phase:02d}_{stamp}_{secrets.token_hex(2)}"


def sha256_files(paths: list[Path]) -> str:
    """Hash names and contents, so that renaming a file also changes the digest."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pinned_requirements(root: Path) -> dict[str, str]:
    lines = (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return dict(re.findall(r"^([\w.-]+)==(\S+)", "\n".join(lines), flags=re.M))


def installed_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class RunContext:
    root: Path
    phase: int
    phase_dir: Path
    run_id: str
    seed: int
    logger: logging.Logger

    def directory(self, kind: str) -> Path:
        path = self.phase_dir / kind / self.run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs(self) -> Path:
        return self.directory("outputs")

    @property
    def reports(self) -> Path:
        return self.directory("reports")

    @property
    def figures(self) -> Path:
        return self.directory("figures")

    @property
    def logs(self) -> Path:
        return self.directory("logs")


def create_context(root: Path, phase: int, phase_dir: Path, seed: int) -> RunContext:
    run_id = new_run_id(phase)
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    ctx = RunContext(root, phase, phase_dir, run_id, seed, logger)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(ctx.logs / "run.log")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return ctx


def write_provenance(ctx: RunContext) -> None:
    """Snapshot the configs, seed and software versions used by this run."""
    snapshot = ctx.outputs / "config_snapshot"
    shutil.copytree(ctx.root / "configs", snapshot)
    provenance = {
        "run_id": ctx.run_id,
        "phase": ctx.phase,
        "started_at_utc": utc_now(),
        "seed": ctx.seed,
        "config_sha256": sha256_files(list((ctx.root / "configs").glob("*.yaml"))),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "installed": {p: installed_version(p) for p in pinned_requirements(ctx.root)},
    }
    (ctx.outputs / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
