"""修复任务的 prompt 构造测试。"""

from __future__ import annotations

from rl_algo.env.prompts import format_feedback
from rl_algo.repair import build_feedback, build_repair_messages

PROBLEM = {"problem_description": "Return x squared.", "starter_code": "def solve(x):\n    pass"}
BUGGY = "def solve(x):\n    return x + 1"
FEEDBACK = "[Execution result] WrongAnswer (0/2 hidden tests passed)\n[Failing case] assert candidate(2) == 4"


def test_messages_include_problem_code_and_feedback():
    messages = build_repair_messages(PROBLEM, BUGGY, FEEDBACK)
    assert len(messages) == 2
    user = messages[1]["content"]
    assert "Return x squared" in user
    assert "return x + 1" in user
    assert "assert candidate(2) == 4" in user


def test_repair_feedback_hides_misleading_hint():
    result = {
        "verdict": "WA",
        "passed": 0,
        "total": 2,
        "first_fail": {"source": "assert candidate(2) == 4", "lhs": "3", "rhs": "4"},
    }
    assert "hidden tests are not shown" in format_feedback(result)
    assert "hidden tests are not shown" not in build_feedback(result)
    assert "assert candidate(2) == 4" in build_feedback(result)
