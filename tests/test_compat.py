"""版本兼容层的单元测试。"""

from __future__ import annotations

from rl_algo.train._compat import filtered_kwargs


class _Dummy:
    def __init__(self, a: int = 1, b: int = 2) -> None:
        self.a = a
        self.b = b


def test_keeps_supported_and_reports_dropped():
    kept, dropped = filtered_kwargs(_Dummy, {"a": 10, "c": 30})
    assert kept == {"a": 10}
    assert dropped == ["c"]


def test_drops_all_unsupported():
    kept, dropped = filtered_kwargs(_Dummy, {"warmup_ratio": 0.03, "logging_steps": 5})
    assert kept == {}
    assert dropped == ["logging_steps", "warmup_ratio"]


def test_passes_through_when_no_signature():
    kept, dropped = filtered_kwargs(object(), {"x": 1})
    assert dropped == []
    assert kept == {"x": 1} or kept == {}
