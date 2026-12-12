"""数学推理任务：R1 风格 RL 的数据格式、答案抽取与奖励。

设计要点
--------
- **答案抽取要宽松**：模型可能写 ``#### 42``、``答案是 42``、``\\boxed{42}``，
  抓最后一个数/表达式即可；
- **归一化要保守**：只做去空格、去千分位、分数/小数互转，避免把错答判对；
- **奖励只用规则**：正确性 + 格式，不引入 reward model（这是 R1-Zero 的做法）。
"""

from __future__ import annotations

import os
import re
from fractions import Fraction
from typing import Any

# 长度奖励可通过环境变量配置（默认 = 最佳综合配置 len1.0/5000）
LENGTH_WEIGHT = float(os.environ.get("MATH_LENGTH_WEIGHT", "1.0"))
LENGTH_CAP = float(os.environ.get("MATH_LENGTH_CAP", "5000"))

_BOXED = "\\boxed{"
FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
HASHED = re.compile(r"####\s*(.+)")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*(?:/\d+)?")

SYSTEM_PROMPT = (
    "You are a math problem solver. Reason step by step, then put the final answer "
    "on a new line in the form: #### <answer>"
)


def _extract_boxed(text: str) -> str:
    """\boxed{...} 里的内容可能含嵌套花括号（如 \\frac{1}{2}），需要配平。"""
    index = text.rfind(_BOXED)
    if index < 0:
        return ""
    start = index + len(_BOXED)
    depth = 1
    position = start
    while position < len(text) and depth > 0:
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
        position += 1
    return text[start : position - 1].strip() if depth == 0 else text[start:].strip()


def extract_answer(text: str) -> str:
    """从生成文本里抽取最终答案；抽不到返回空串。"""
    if not text:
        return ""
    boxed = _extract_boxed(text)
    if boxed:
        return boxed
    hashed = HASHED.findall(text)
    if hashed:
        return hashed[-1].strip().split("\n")[0].strip()
    numbers = NUMBER.findall(text.replace("$", ""))
    return numbers[-1].strip() if numbers else ""


def normalize_answer(text: str) -> str:
    """去掉千分位、空格、末尾句号，把 ``1/2`` 与 ``0.5`` 统一成同一表示。"""
    cleaned = str(text or "").strip()
    cleaned = cleaned.replace(",", "").replace("$", "").replace("%", "")
    cleaned = cleaned.strip().rstrip(".").strip()
    cleaned = cleaned.replace(" ", "")
    # LaTeX 分式 → 普通分式，便于数值比较
    cleaned = FRAC.sub(lambda match: f"{match.group(1)}/{match.group(2)}", cleaned)
    if not cleaned:
        return ""
    try:
        if "/" in cleaned and re.fullmatch(r"-?\d+/\d+", cleaned):
            return f"{float(Fraction(cleaned)):.6f}"
        return f"{float(cleaned):.6f}"
    except (ValueError, ZeroDivisionError):
        return cleaned.lower()


def is_correct(prediction: str, gold: str) -> bool:
    predicted = normalize_answer(extract_answer(prediction))
    target = normalize_answer(gold)
    return bool(predicted) and predicted == target


def has_format(text: str) -> bool:
    text = text or ""
    return bool(HASHED.search(text)) or bool(_extract_boxed(text))


def math_rewards() -> list[Any]:
    """返回 TRL 兼容的奖励函数列表；数据集需要 ``gold`` 列。"""

    def correct(prompts: list[Any], completions: list[Any], gold: list[str] | None = None, **_: Any) -> list[float]:
        if gold is None:
            raise ValueError("数学任务需要数据集里的 gold 列")
        return [1.0 if is_correct(str(c), str(g)) else 0.0 for c, g in zip(completions, gold)]

    def format_bonus(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        return [0.2 if has_format(str(c)) else 0.0 for c in completions]

    def length_bonus(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        """长度奖励：权重/上限由 MATH_LENGTH_WEIGHT、MATH_LENGTH_CAP 控制。"""
        return [LENGTH_WEIGHT * min(len(str(c)) / LENGTH_CAP, 1.0) for c in completions]

    return [correct, format_bonus, length_bonus]


def build_math_prompt(question: str, *, has_chat_template: bool) -> Any:
    """有 chat template 时返回消息列表，否则返回纯文本（DeepSeekMath 是 base 模型）。"""
    if has_chat_template:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    return f"Question: {question}\nAnswer: Let's think step by step.\n"
