"""Host-memory policy checks for guarded model startup."""

from __future__ import annotations

from dataclasses import dataclass

from .loading_diagnostics import memory_snapshot


@dataclass(frozen=True)
class StartupMemoryGuard:
    """Check host memory without starting or stopping workloads."""

    min_available_kib: int = 16 * 1024 * 1024
    max_swap_growth_kib: int = 512 * 1024

    def __post_init__(self):
        if type(self.min_available_kib) is not int or self.min_available_kib <= 0:
            raise ValueError("min_available_kib must be a positive integer")
        if type(self.max_swap_growth_kib) is not int or self.max_swap_growth_kib < 0:
            raise ValueError("max_swap_growth_kib must be a non-negative integer")

    def check(self, baseline=None):
        current = memory_snapshot()
        baseline = current if baseline is None else baseline
        available = current.get("mem_available_kib")
        swap = current.get("swap_used_kib")
        baseline_swap = baseline.get("swap_used_kib")
        if available is not None and available < self.min_available_kib:
            return False, "available_memory_below_limit", current
        if swap is not None and baseline_swap is not None and swap - baseline_swap > self.max_swap_growth_kib:
            return False, "swap_growth_above_limit", current
        return True, "within_limits", current
