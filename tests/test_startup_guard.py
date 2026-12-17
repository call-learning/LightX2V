import pytest

from lightx2v.common.offload.startup_guard import StartupMemoryGuard


def test_startup_guard_accepts_memory_within_limits(monkeypatch):
    samples = iter(
        [
            {"mem_available_kib": 20_000, "swap_used_kib": 100},
            {"mem_available_kib": 19_000, "swap_used_kib": 200},
        ]
    )
    monkeypatch.setattr(
        "lightx2v.common.offload.startup_guard.memory_snapshot",
        lambda: next(samples),
    )

    guard = StartupMemoryGuard(min_available_kib=10_000, max_swap_growth_kib=200)
    baseline = guard.check()[2]
    assert guard.check(baseline)[:2] == (True, "within_limits")


def test_startup_guard_rejects_swap_growth(monkeypatch):
    monkeypatch.setattr(
        "lightx2v.common.offload.startup_guard.memory_snapshot",
        lambda: {"mem_available_kib": 20_000, "swap_used_kib": 1_000},
    )
    guard = StartupMemoryGuard(min_available_kib=10_000, max_swap_growth_kib=100)

    ok, reason, _ = guard.check({"mem_available_kib": 20_000, "swap_used_kib": 800})

    assert not ok
    assert reason == "swap_growth_above_limit"


def test_startup_guard_rejects_invalid_policy():
    with pytest.raises(ValueError):
        StartupMemoryGuard(min_available_kib=0)
    with pytest.raises(ValueError):
        StartupMemoryGuard(max_swap_growth_kib=-1)
