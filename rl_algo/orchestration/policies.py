"""三种策略：固定脚本、随机、表格 Q-learning。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from rl_algo.orchestration.env import ACTION_TO_ID, ACTIONS


class Policy:
    name = "base"

    def reset(self) -> None:  # 每个 episode 开始时调用
        return None

    def act(self, state: int, env: Any = None) -> int:
        raise NotImplementedError

    def observe(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        return None

    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    def load(self, path: str | Path) -> None:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def act(self, state: int, env: Any = None) -> int:
        return self.rng.randrange(len(ACTIONS))


class FixedScript(Policy):
    """固定流程：先跑公开样例，再对拍，再修，最后提交。

    脚本用完后交替 fix / submit，模拟"不断重试"的朴素做法。
    """

    name = "fixed"

    def __init__(self, script: tuple[str, ...] = ("run_public", "fuzz", "fix", "submit")) -> None:
        self.script = [ACTION_TO_ID[name] for name in script]
        self.position = 0
        self.last_verdict = "NONE"

    def reset(self) -> None:
        self.position = 0
        self.last_verdict = "NONE"

    def act(self, state: int, env: Any = None) -> int:
        if self.position < len(self.script):
            action = self.script[self.position]
            self.position += 1
            return action
        # 脚本用完后：还没提交过就提交，否则修一次再提交
        action = ACTION_TO_ID["submit"] if self.position % 2 == 0 else ACTION_TO_ID["fix"]
        self.position += 1
        return action


class Heuristic(Policy):
    """手写规则：先跑公开样例，过了就提交；没过就对拍、修两次、再提交。

    这是"人类直觉"版本，作为 Q-learning 的强基线——学出来的策略打不过它就没意义。
    """

    name = "heuristic"

    def reset(self) -> None:
        return None

    def act(self, state: int, env: Any = None) -> int:
        if env is None:
            return ACTION_TO_ID["submit"]
        remaining = env.budget - env.steps_used
        if env.steps_used == 0:
            return ACTION_TO_ID["run_public"]
        if env.pass_ratio >= 1.0:
            return ACTION_TO_ID["submit"]
        if env.resamples < 2 and remaining >= 2:
            return ACTION_TO_ID["resample"]
        if not env.fuzzed and remaining >= 3:
            return ACTION_TO_ID["fuzz"]
        if env.fixes < 2 and remaining >= 2:
            return ACTION_TO_ID["fix"]
        return ACTION_TO_ID["submit"]


class QLearning(Policy):
    """表格 Q-learning，ε-greedy，γ=1（有限时域）。"""

    name = "qlearning"

    def __init__(
        self,
        n_states: int,
        n_actions: int = len(ACTIONS),
        *,
        alpha: float = 0.2,
        gamma: float = 1.0,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.rng = random.Random(seed)
        self.q = [[0.0] * n_actions for _ in range(n_states)]

    def reset(self) -> None:
        return None

    def act(self, state: int, env: Any = None) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        row = self.q[state]
        best = max(row)
        candidates = [index for index, value in enumerate(row) if value == best]
        return self.rng.choice(candidates)

    def observe(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        target = reward if done else reward + self.gamma * max(self.q[next_state])
        self.q[state][action] += self.alpha * (target - self.q[state][action])

    def decay(self, factor: float = 0.995) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * factor)

    def greedy_actions(self, state: int) -> list[str]:
        row = self.q[state]
        best = max(row)
        return [ACTIONS[index] for index, value in enumerate(row) if value == best]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"q": self.q, "epsilon": self.epsilon}, ensure_ascii=False), encoding="utf-8"
        )

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.q = payload["q"]
        self.epsilon = payload.get("epsilon", self.epsilon_min)


def state_heuristic_action(state: int) -> int:
    """从紧凑状态反推"人类直觉"动作，用于 Q 表热启动。

    状态编码：难度(2) × 公开通过档(3) × 步数档(5) × 判定档(4)
    """
    remainder = state % 60
    pass_bucket = remainder // 20
    rest = remainder % 20
    step_bucket = rest // 4
    if pass_bucket == 2:
        return ACTION_TO_ID["submit"]
    if step_bucket == 0:
        return ACTION_TO_ID["run_public"]
    if pass_bucket == 0:
        return ACTION_TO_ID["resample"]
    return ACTION_TO_ID["fix"]


def warm_start_qtable(policy: "QLearning", *, value: float = 1.0, epsilon: float = 0.2) -> None:
    """用规则策略初始化 Q 表，并降低探索率。"""
    for state in range(policy.n_states):
        policy.q[state][state_heuristic_action(state)] = value
    policy.epsilon = epsilon


def build_policy(
    name: str,
    n_states: int,
    *,
    seed: int = 0,
    qtable: str | None = None,
    script: str | None = None,
) -> Policy:
    if name == "fixed":
        if script:
            actions = tuple(part.strip() for part in script.split(",") if part.strip())
            return FixedScript(actions)
        return FixedScript()
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "heuristic":
        return Heuristic()
    if name == "qlearning":
        policy = QLearning(n_states, seed=seed)
        if qtable:
            policy.load(qtable)
            policy.epsilon = policy.epsilon_min
        return policy
    raise ValueError(f"未知策略: {name}")
