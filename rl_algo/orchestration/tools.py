"""四个工具：submit / run_public / fuzz / fix。

设计原则
--------
- **submit 不暴露失败用例**：只回 AC/WA，逼策略先花调用去收集信息；
- **run_public 用题面里的公开样例**：把 ``input_output`` 拼成断言，复用判题沙箱；
- **fuzz 用 LLM 造测试**：生成断言后用参考解验证，无效测试直接丢弃；
- **fix 是唯一的"改代码"动作**：把上一次失败信息喂回去。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rl_algo.env.judge import evaluate
from rl_algo.env.prompts import extract_code, format_feedback

FUZZ_SYSTEM = (
    "You write unit tests for a Python function. "
    "Output ONLY assert statements of the form: "
    "assert candidate(**dict(arg=value, ...)) == expected. "
    "Do not write function definitions, imports, or explanations."
)

FIX_SYSTEM = (
    "You are an expert Python programmer fixing a failing solution. "
    "Given the execution feedback, change the code so the failing case passes "
    "without breaking the cases that already pass. Prefer the smallest fix. "
    "Output ONLY one Python code block."
)

_ASSERT_LINE = re.compile(r"^\s*assert\s+.+$", re.MULTILINE)


@dataclass
class ToolResult:
    name: str
    verdict: str
    pass_ratio: float = 0.0
    feedback: str = ""
    cost: int = 1
    detail: dict[str, Any] = field(default_factory=dict)


def _judge(problem: dict[str, Any], code: str, test_source: str) -> dict[str, Any]:
    return evaluate(dict(problem, test=test_source), code, case_timeout_s=1.5, timeout_s=10.0)


def build_public_test(problem: dict[str, Any], limit: int = 3) -> str | None:
    """把题面的公开样例拼成 ``check`` 函数；解析失败返回 None。"""
    pairs = problem.get("input_output") or []
    lines = ["def check(candidate):"]
    for pair in pairs[:limit]:
        try:
            input_text = str(pair.get("input", "")).strip()
            output_text = str(pair.get("output", "")).strip()
            if not input_text or not output_text:
                continue
            lines.append(f"    assert candidate(**dict({input_text})) == ({output_text})")
        except Exception:  # noqa: BLE001
            continue
    if len(lines) == 1:
        return None
    source = "\n".join(lines) + "\n"
    try:
        compile(source, "<public>", "exec")
    except SyntaxError:
        return None
    return source


def extract_asserts(text: str, limit: int = 5) -> list[str]:
    """从模型输出里抽出 assert 行（忽略围栏和解释文字）。"""
    body = extract_code(text) or text or ""
    lines = [line.strip() for line in _ASSERT_LINE.findall(body)]
    return [line for line in lines if line.startswith("assert")][:limit]


def tool_submit(problem: dict[str, Any], code: str) -> ToolResult:
    result = _judge(problem, code, problem["test"])
    if result["verdict"] == "AC":
        return ToolResult("submit", "AC", 1.0, "[Submit] Accepted.", detail=result)
    return ToolResult(
        "submit",
        result["verdict"],
        result.get("pass_ratio", 0.0),
        "[Submit] Not accepted. Hidden test cases are not shown; "
        "use other tools to gather information before submitting again.",
        detail=result,
    )


def tool_run_public(problem: dict[str, Any], code: str) -> ToolResult:
    source = build_public_test(problem)
    if source is None:
        return ToolResult("run_public", "NA", 0.0, "[Public] No parseable public examples.", cost=0)
    result = _judge(problem, code, source)
    return ToolResult(
        "run_public",
        result["verdict"],
        result.get("pass_ratio", 0.0),
        format_feedback(result),
        detail=result,
    )


def tool_fuzz(problem: dict[str, Any], code: str, llm: Any, *, cases: int = 5) -> ToolResult:
    """让模型写额外测试，先用参考解验证，再拿候选代码跑。"""
    description = str(problem.get("problem_description", ""))[:1500]
    starter = str(problem.get("starter_code", ""))[:800]
    prompt = (
        f"### Problem\n{description}\n\n"
        f"### Function signature\n```python\n{starter}\n```\n\n"
        f"### Task\nWrite {cases} assert statements covering edge cases, e.g.\n"
        "assert candidate(**dict(nums=[1,2], target=3)) == [0, 1]\n"
        "Arguments must be keyword arguments matching the signature."
    )
    raw = llm.chat(
        [{"role": "system", "content": FUZZ_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.4,
    )
    asserts = extract_asserts(raw, limit=cases)
    if not asserts:
        return ToolResult("fuzz", "NA", 0.0, "[Fuzz] The model produced no usable assertions.", cost=1)

    # 逐条验证：模型造的断言里通常只有一部分是对的，整包丢弃会让 fuzz 几乎失效
    reference_code = str(problem.get("completion") or "")
    valid: list[str] = []
    for line in asserts:
        single = "def check(candidate):\n    " + line + "\n"
        if _judge(problem, reference_code, single)["verdict"] == "AC":
            valid.append(line)
    if not valid:
        return ToolResult(
            "fuzz",
            "NA",
            0.0,
            "[Fuzz] None of the generated assertions agree with the reference solution.",
            cost=1,
            detail={"total": len(asserts)},
        )
    asserts = valid
    source = "def check(candidate):\n" + "\n".join(f"    {line}" for line in asserts) + "\n"

    result = _judge(problem, code, source)
    return ToolResult(
        "fuzz",
        result["verdict"],
        result.get("pass_ratio", 0.0),
        format_feedback(result),
        detail=dict(result, asserts=asserts),
    )


def tool_resample(
    problem: dict[str, Any], code: str, llm: Any, *, current_ratio: float = 0.0, temperature: float = 0.6
) -> ToolResult:
    """不看反馈，直接重新生成一版（best-of-N 的单步版本）。

    弱模型"照反馈改"的命中率很低，但"再写一遍"往往有效——这是采样预算的分配问题。
    """
    from rl_algo.env.prompts import build_turn1

    raw = llm.chat(build_turn1(problem), temperature=temperature)
    new_code = extract_code(raw)
    if not new_code:
        return ToolResult("resample", "NA", 0.0, "[Resample] The model produced no code.", cost=1)

    public_source = build_public_test(problem)
    if public_source is None:
        return ToolResult(
            "resample", "NA", 0.0, "[Resample] New draft generated; no public tests to verify.",
            cost=1, detail={"code": new_code},
        )
    result = _judge(problem, new_code, public_source)
    ratio = float(result.get("pass_ratio", 0.0) or 0.0)
    accepted = ratio > current_ratio
    # 择优而非替换：新草稿只有在公开样例上更好时才保留
    detail = dict(result, code=new_code if accepted else code, accepted=accepted, candidate=new_code)
    feedback = format_feedback(result)
    if not accepted:
        feedback = "[Resample] New draft is not better on public tests; kept the previous one.\n" + feedback
    return ToolResult("resample", result["verdict"], ratio, feedback, detail=detail)


def tool_fix(
    problem: dict[str, Any], code: str, feedback: str, llm: Any, *, current_ratio: float = 0.0
) -> ToolResult:
    description = str(problem.get("problem_description", ""))[:1500]
    prompt = (
        f"### Problem\n{description}\n\n"
        f"### Your previous solution\n```python\n{code}\n```\n\n"
        f"### Execution feedback\n{feedback or 'No feedback yet.'}\n\n"
        "### Task\nFix the code. Output the complete corrected solution in one Python code block."
    )
    raw = llm.chat(
        [{"role": "system", "content": FIX_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.2,
    )
    new_code = extract_code(raw)
    if not new_code:
        return ToolResult("fix", "NA", 0.0, "[Fix] The model did not produce code.", cost=1)

    # 只在公开样例上验证：隐藏测试的"揭晓"必须由 submit 完成，
    # 否则 submit 这个动作就没有存在意义了。
    public_source = build_public_test(problem)
    if public_source is None:
        return ToolResult(
            "fix", "NA", 0.0, "[Fix] Patch applied; no public tests available to verify.",
            cost=1, detail={"code": new_code},
        )
    result = _judge(problem, new_code, public_source)
    ratio = float(result.get("pass_ratio", 0.0) or 0.0)
    # 必须严格变好才接受：两边都是 0（还没跑过公开样例）时不能替换，
    # 否则弱模型的劣质修改会覆盖掉本来正确的草稿
    accepted = ratio > current_ratio
    detail = dict(result, code=new_code if accepted else code, accepted=accepted, candidate=new_code)
    return ToolResult(
        "fix",
        result["verdict"],
        max(ratio, current_ratio),
        format_feedback(result),
        detail=detail,
    )
