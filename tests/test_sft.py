"""SFT 数据校验的单元测试（纯函数）。"""

from __future__ import annotations

from rl_algo.train.sft import validate_records


def _record(task_id: str = "a", completion: str = "```python\ndef solve(x):\n    return x\n```"):
    return {
        "task_id": task_id,
        "prompt": [{"role": "user", "content": "solve"}],
        "completion": completion,
    }


def test_keeps_valid_records():
    kept, problems = validate_records([_record()])
    assert len(kept) == 1
    assert problems == []
    assert kept[0]["_code"].startswith("def solve")


def test_drops_missing_fields():
    kept, problems = validate_records([{"task_id": "b", "prompt": [], "completion": "x"}])
    assert kept == []
    assert "缺字段" in problems[0]


def test_drops_empty_completion():
    kept, problems = validate_records([_record("c", completion="```python\n```")])
    assert kept == []
    assert "参考解为空" in problems[0]


def test_falls_back_to_raw_completion_without_fence():
    kept, _ = validate_records([_record("d", completion="def solve(x):\n    return x\n")])
    assert kept and kept[0]["_code"].startswith("def solve")
