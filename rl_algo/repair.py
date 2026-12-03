"""代码修复任务：给定「题目 + 有 bug 的代码 + 一个失败用例」，让模型改对。

为什么单独做一个任务
--------------------
从零写题的通过率只有个位数，RL 的信号太稀疏；而"修一个已有错误"的成功率高得多
（失败用例直接给出了输入/期望/实际），是同一个判题流水线下更容易出结果的任务形态。
"""

from __future__ import annotations

from typing import Any

from rl_algo.env.prompts import format_feedback

REPAIR_SYSTEM = (
    "You are an expert Python programmer fixing a failing solution. "
    "The failing test case is given explicitly. Make the smallest change that fixes it "
    "without breaking other cases. Output ONLY one Python code block."
)

MAX_DESCRIPTION = 2000


def build_repair_messages(
    problem: dict[str, Any], buggy_code: str, feedback: str
) -> list[dict[str, str]]:
    description = str(problem.get("problem_description", ""))[:MAX_DESCRIPTION]
    starter = str(problem.get("starter_code", ""))[:800]
    user = (
        f"### Problem\n{description}\n\n"
        f"### Function signature\n```python\n{starter}\n```\n\n"
        f"### Current (incorrect) solution\n```python\n{str(buggy_code).strip()}\n```\n\n"
        f"### Execution feedback\n{feedback}\n\n"
        "### Task\nFix the code so that it passes. Output the complete corrected solution "
        "in one Python code block."
    )
    return [
        {"role": "system", "content": REPAIR_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_feedback(judge_result: dict[str, Any]) -> str:
    """修复任务的反馈：展示失败用例，但不带"隐藏测试不可见"的提示。"""
    return format_feedback(judge_result, show_hint=False)
