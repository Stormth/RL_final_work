"""配对 bootstrap 的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_runs import paired_bootstrap  # noqa: E402


def test_identical_samples_have_zero_difference():
    a = [0.0, 0.5, 1.0, 0.25]
    mean, lo, hi, reverse = paired_bootstrap(a, a, n_boot=500)
    assert mean == 0.0
    assert lo <= 0.0 <= hi
    assert reverse == 0.5


def test_constant_shift_is_detected():
    a = [x + 0.2 for x in [0.0, 0.25, 0.5, 0.75, 1.0, 0.125]]
    b = [0.0, 0.25, 0.5, 0.75, 1.0, 0.125]
    mean, lo, hi, _ = paired_bootstrap(a, b, n_boot=500)
    assert mean > 0
    assert lo > 0


def test_rejects_mismatched_lengths():
    try:
        paired_bootstrap([0.1], [0.1, 0.2], n_boot=10)
    except ValueError as exc:
        assert "等长" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("应当抛出 ValueError")
