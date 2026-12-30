"""Run work in fresh processes that never load PyTorch, which LightGBM requires on macOS."""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import Any


def _end_with_parent() -> None:
    """Close this worker when its parent dies. A killed parent cannot do it."""
    parent = multiprocessing.parent_process()

    def watch() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def isolated_pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=_end_with_parent
    )


def map_isolated(work: Callable[..., Any], arguments: Iterable[tuple], workers: int | None = None) -> list[Any]:
    """Call work(*args) for each tuple, in order. `work` must be importable without PyTorch."""
    count = workers or max(1, (os.cpu_count() or 2) // 2)
    with isolated_pool(count) as pool:
        return [f.result() for f in [pool.submit(work, *a) for a in arguments]]
