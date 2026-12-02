"""ToolChainEnv：把"下一步调哪个工具"建模成有限时域 MDP。

状态是离散特征元组（便于表格 Q-learning），动作 4 个，预算 T 步。
奖励 = 终局 AC 得 +1，每次真实 LLM 调用扣 λ（submit / run_public 不调模型，不扣）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl_algo.env.prompts import build_turn1
from rl_algo.orchestration.tools import (
    ToolResult,
    tool_fix,
    tool_fuzz,
    tool_resample,
    tool_run_public,
    tool_submit,
)

ACTIONS = ("submit", "run_public", "fuzz", "resample", "fix")
ACTION_TO_ID = {name: index for index, name in enumerate(ACTIONS)}
VERDICTS = ("NONE", "AC", "WA", "RE", "TLE", "CE")


@dataclass
class StepInfo:
    action: str
    tool: ToolResult
    llm_calls: int
    steps_used: int
    code: str


class ToolChainEnv:
    def __init__(
        self,
        problem: dict[str, Any],
        llm: Any,
        *,
        budget: int = 8,
        lam: float = 0.05,
        temperature: float = 0.2,
        max_new_tokens: int = 768,
    ) -> None:
        self.problem = problem
        self.llm = llm
        self.budget = budget
        self.lam = lam
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        # 注意：不在 __init__ 里调用 reset()，否则调用方再 reset 会白跑一次首解生成
        self.code = ""
        self.steps_used = 0
        self.llm_calls = 0
        self.last_verdict = "NONE"
        self.pass_ratio = 0.0
        self.fuzzed = False
        self.resamples = 0
        self.fixes = 0
        self.last_feedback = ""
        self.submitted = False
        self.success = False
        self.done = True  # 必须先 reset() 才能 step

    # ---- 状态 ----
    def reset(self) -> int:
        self.code = ""
        self.steps_used = 0
        self.llm_calls = 0
        self.last_verdict = "NONE"
        self.pass_ratio = 0.0
        self.fuzzed = False
        self.resamples = 0
        self.fixes = 0
        self.last_feedback = ""
        self.submitted = False
        self.success = False
        self.done = False
        self._initial_draft()
        return self.state()

    def _initial_draft(self) -> None:
        """首解本身也算一次模型调用（它决定了下限）。"""
        raw = self.llm.chat(
            build_turn1(self.problem),
            temperature=self.temperature,
            max_new_tokens=self.max_new_tokens,
        )
        self.llm_calls += 1
        from rl_algo.env.prompts import extract_code

        self.code = extract_code(raw) or str(self.problem.get("starter_code") or "")

    def state(self) -> int:
        difficulty = 0 if str(self.problem.get("difficulty")) == "Easy" else 1
        step_bucket = min(self.steps_used, 3)
        verdict_index = VERDICTS.index(self.last_verdict) if self.last_verdict in VERDICTS else 0
        pass_bucket = 0 if self.pass_ratio <= 0 else (2 if self.pass_ratio >= 1 else 1)
        fuzzed = 1 if self.fuzzed else 0
        fix_bucket = min(self.fixes, 2)
        resample_bucket = min(self.resamples, 2)
        index = difficulty
        for size, value in (
            (4, step_bucket),
            (6, verdict_index),
            (3, pass_bucket),
            (2, fuzzed),
            (3, resample_bucket),
            (3, fix_bucket),
        ):
            index = index * size + value
        return index

    @staticmethod
    def state_size() -> int:
        return 2 * 4 * 6 * 3 * 2 * 3 * 3

    # ---- 交互 ----
    def step(self, action: int) -> tuple[int, float, bool, StepInfo]:
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset()")
        name = ACTIONS[action]
        reward = 0.0
        tool: ToolResult

        if name == "submit":
            tool = tool_submit(self.problem, self.code)
            self.last_verdict = tool.verdict
            self.submitted = True
            if tool.verdict == "AC":
                self.done = True
                self.success = True
                reward += 1.0
        elif name == "run_public":
            tool = tool_run_public(self.problem, self.code)
            if tool.verdict not in {"NA"}:
                self.last_verdict = tool.verdict
            self.pass_ratio = tool.pass_ratio
        elif name == "fuzz":
            tool = tool_fuzz(self.problem, self.code, self.llm)
            self.llm_calls += 1
            reward -= self.lam
            self.fuzzed = True
            if tool.verdict not in {"NA"}:
                self.last_verdict = tool.verdict
                self.pass_ratio = tool.pass_ratio
        elif name == "resample":
            tool = tool_resample(
                self.problem, self.code, self.llm, current_ratio=self.pass_ratio
            )
            self.llm_calls += 1
            reward -= self.lam
            self.resamples += 1
            if tool.detail.get("accepted") and tool.detail.get("candidate"):
                self.code = tool.detail["candidate"]
            if tool.verdict not in {"NA"}:
                self.last_verdict = tool.verdict
                self.pass_ratio = tool.pass_ratio
        else:  # fix
            tool = tool_fix(
                self.problem,
                self.code,
                self.last_feedback or tool_summary(self),
                self.llm,
                current_ratio=self.pass_ratio,
            )
            self.llm_calls += 1
            reward -= self.lam
            self.fixes += 1
            if tool.detail.get("accepted") and tool.detail.get("candidate"):
                self.code = tool.detail["candidate"]
            if tool.verdict not in {"NA"}:
                self.last_verdict = tool.verdict
                self.pass_ratio = tool.pass_ratio

        self.last_feedback = tool.feedback
        self.steps_used += 1
        if self.steps_used >= self.budget:
            self.done = True

        info = StepInfo(
            action=name,
            tool=tool,
            llm_calls=self.llm_calls,
            steps_used=self.steps_used,
            code=self.code,
        )
        return self.state(), reward, self.done, info


def tool_summary(env: "ToolChainEnv") -> str:
    return f"[Status] last verdict={env.last_verdict}, pass_ratio={env.pass_ratio:.2f}"
