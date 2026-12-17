"""Host-memory diagnostics for checkpoint loading phases."""

from __future__ import annotations

import os
import resource
import time
from contextlib import contextmanager
from pathlib import Path

from loguru import logger


def memory_snapshot() -> dict:
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    except (FileNotFoundError, ValueError):
        pass
    swap_total = values.get("SwapTotal")
    swap_free = values.get("SwapFree")
    return {
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mem_available_kib": values.get("MemAvailable"),
        "swap_used_kib": None if swap_total is None or swap_free is None else swap_total - swap_free,
    }


@contextmanager
def loading_phase(name: str, *, mode: str, logger_=logger):
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    started = time.monotonic()
    logger_.info("Checkpoint loading phase started: name={} mode={} rank={} memory={}", name, mode, rank, memory_snapshot())
    try:
        yield
    finally:
        logger_.info(
            "Checkpoint loading phase finished: name={} mode={} rank={} duration_seconds={:.3f} memory={}",
            name,
            mode,
            rank,
            time.monotonic() - started,
            memory_snapshot(),
        )


__all__ = ["loading_phase", "memory_snapshot"]
