"""编排层的单元测试：不需要模型，用 FakeLLM 驱动。"""

from __future__ import annotations

from rl_algo.orchestration.env import ACTIONS, ACTION_TO_ID, ToolChainEnv
from rl_algo.orchestration.llm import FakeLLM
from rl_algo.orchestration.policies import FixedScript, QLearning, RandomPolicy
from rl_algo.orchestration.tools import build_public_test, extract_asserts, tool_run_public

PROBLEM = {
    "task_id": "square",
    "entry_point": "solve",
    "preamble": "",
    "difficulty": "Easy",
    "problem_description": "Return x squared.",
    "starter_code": "def solve(x):\n    pass",
    "test": "def check(candidate):\n    assert candidate(2) == 4\n    assert candidate(3) == 9\n",
    "completion": "def solve(x):\n    return x * x\n",
    "input_output": [{"input": "x = 2", "output": "4"}, {"input": "x = 3", "output": "9"}],
}

WRONG = "```python\ndef solve(x):\n    return x\n```"
FIXED = "```python\ndef solve(x):\n    return x * x\n```"
FUZZ = "```python\nassert candidate(**dict(x=5)) == 25\n```"


def test_build_public_test_from_examples():
    source = build_public_test(PROBLEM)
    assert source is not None
    assert "candidate(**dict(x = 2))" in source
    compile(source, "<t>", "exec")


def test_run_public_detects_wrong_code():
    result = tool_run_public(PROBLEM, "def solve(x):\n    return x\n")
    assert result.verdict == "WA"
    assert result.pass_ratio == 0.0


def test_extract_asserts_ignores_prose():
    text = "Here are tests:\n```python\nassert candidate(**dict(x=1)) == 1\n```\ndone"
    assert extract_asserts(text) == ["assert candidate(**dict(x=1)) == 1"]


def test_env_initial_draft_and_submit():
    env = ToolChainEnv(PROBLEM, FakeLLM([FIXED]), budget=4)
    state = env.reset()
    assert isinstance(state, int)
    assert env.code.startswith("def solve")
    _, reward, done, info = env.step(ACTION_TO_ID["submit"])
    assert info.tool.verdict == "AC"
    assert done is True
    assert reward == 1.0


def test_env_without_llm_call_on_public():
    llm = FakeLLM([WRONG])
    env = ToolChainEnv(PROBLEM, llm, budget=4)
    env.reset()
    calls_before = env.llm_calls
    env.step(ACTION_TO_ID["run_public"])
    assert env.llm_calls == calls_before  # 公开样例不调模型


def test_fuzz_marks_state_and_costs_a_call():
    llm = FakeLLM([WRONG, FUZZ])
    env = ToolChainEnv(PROBLEM, llm, budget=4, lam=0.1)
    env.reset()
    _, reward, _, info = env.step(ACTION_TO_ID["fuzz"])
    assert env.fuzzed is True
    assert env.llm_calls == 2
    assert reward == -0.1
    assert info.tool.verdict == "WA"


def test_fix_updates_code_and_verifies_on_public():
    llm = FakeLLM([WRONG, FIXED])
    env = ToolChainEnv(PROBLEM, llm, budget=4)
    env.reset()
    _, _, _, info = env.step(ACTION_TO_ID["fix"])
    assert "x * x" in env.code
    assert info.tool.verdict == "AC"  # 公开样例通过，但还没提交


def test_budget_exhaustion_ends_episode():
    env = ToolChainEnv(PROBLEM, FakeLLM([WRONG]), budget=2)
    env.reset()
    env.step(ACTION_TO_ID["run_public"])
    _, _, done, _ = env.step(ACTION_TO_ID["run_public"])
    assert done is True


def test_state_space_is_finite_and_stable():
    env = ToolChainEnv(PROBLEM, FakeLLM([WRONG]), budget=4)
    state = env.reset()
    assert 0 <= state < ToolChainEnv.state_size()
    assert env.state() == state  # 无动作时状态不变


def test_fixed_script_reaches_submit():
    llm = FakeLLM([WRONG, FUZZ, FIXED])
    env = ToolChainEnv(PROBLEM, llm, budget=8)
    policy = FixedScript()
    state = env.reset()
    policy.reset()
    seen = []
    while not env.done:
        action = policy.act(state)
        seen.append(ACTIONS[action])
        state, _, _, _ = env.step(action)
    assert "submit" in seen
    assert env.last_verdict in {"AC", "WA", "RE", "CE", "TLE"}


def test_qlearning_update_moves_toward_reward():
    policy = QLearning(n_states=4, alpha=0.5, epsilon=0.0)
    policy.observe(0, 1, 1.0, 1, True)
    assert policy.q[0][1] == 0.5


def test_qlearning_greedy_is_deterministic_with_epsilon_zero():
    policy = QLearning(n_states=4, epsilon=0.0)
    policy.q[2][3] = 5.0
    assert policy.act(2) == 3


def test_random_policy_is_seeded():
    a = RandomPolicy(seed=7)
    b = RandomPolicy(seed=7)
    assert [a.act(0) for _ in range(5)] == [b.act(0) for _ in range(5)]


def test_success_requires_submit():
    """通过公开样例不等于成功：必须 submit 且在隐藏测试上 AC。"""
    llm = FakeLLM([WRONG, FIXED])
    env = ToolChainEnv(PROBLEM, llm, budget=4)
    env.reset()
    _, _, _, info = env.step(ACTION_TO_ID["fix"])
    assert info.tool.verdict == "AC"      # 公开样例通过
    assert env.success is False            # 但没提交，不算成功


def test_heuristic_runs_public_first_then_submits():
    from rl_algo.orchestration.policies import Heuristic

    env = ToolChainEnv(PROBLEM, FakeLLM([FIXED]), budget=8)
    policy = Heuristic()
    state = env.reset()
    assert policy.act(state, env) == ACTION_TO_ID["run_public"]
    state, _, _, _ = env.step(ACTION_TO_ID["run_public"])
    assert policy.act(state, env) == ACTION_TO_ID["submit"]  # 公开全过 → 提交


def test_fuzz_keeps_only_asserts_valid_for_reference():
    from rl_algo.orchestration.tools import tool_fuzz

    # 第 1 条对参考解成立，第 2 条不成立 → 只保留第 1 条
    llm = FakeLLM(["```python\nassert candidate(**dict(x=2)) == 4\nassert candidate(**dict(x=3)) == 10\n```"])
    result = tool_fuzz(PROBLEM, "def solve(x):\n    return x\n", llm)
    assert result.verdict == "WA"
    assert len(result.detail["asserts"]) == 1


def test_resample_replaces_code_and_costs_a_call():
    llm = FakeLLM([WRONG, FIXED])
    env = ToolChainEnv(PROBLEM, llm, budget=4, lam=0.1)
    env.reset()
    _, reward, _, info = env.step(ACTION_TO_ID["resample"])
    assert "x * x" in env.code
    assert info.tool.verdict == "AC"   # 公开样例通过
    assert reward == -0.1
    assert env.resamples == 1
    assert env.success is False        # 仍未提交


def test_resample_rejects_worse_candidate():
    """择优语义：新草稿在公开样例上更差时，必须保留原来的代码。"""
    llm = FakeLLM([FIXED, WRONG])
    env = ToolChainEnv(PROBLEM, llm, budget=4)
    env.reset()                                  # 初始草稿 = FIXED（正确）
    env.step(ACTION_TO_ID["run_public"])         # 公开样例全过
    _, _, _, info = env.step(ACTION_TO_ID["resample"])
    assert info.tool.detail["accepted"] is False
    assert "x * x" in env.code                   # 没有被劣质样本替换


def test_fix_rejected_when_public_not_better():
    """两边公开通过率都是 0 时，不能采纳修改（否则劣质修改会覆盖好草稿）。"""
    llm = FakeLLM([WRONG, "```python\ndef solve(x):\n    return 0\n```"])
    env = ToolChainEnv(PROBLEM, llm, budget=4)
    env.reset()                       # 初始：return x（公开失败）
    _, _, _, info = env.step(ACTION_TO_ID["fix"])
    assert info.tool.detail["accepted"] is False
    assert "return x" in env.code      # 原草稿保留
