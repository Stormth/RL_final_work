"""数学任务的答案抽取与判分测试。"""

from __future__ import annotations

from rl_algo.math_task import extract_answer, has_format, is_correct, normalize_answer


def test_extracts_hash_answer():
    assert extract_answer("推理过程...\n#### 42") == "42"


def test_extracts_boxed_answer():
    assert extract_answer("所以结果是 \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


def test_falls_back_to_last_number():
    assert extract_answer("答案是 1234，因为...") == "1234"


def test_normalizes_thousands_and_decimals():
    assert normalize_answer("1,234") == "1234.000000"
    assert normalize_answer("0.5") == "0.500000"
    assert normalize_answer("1/2") == "0.500000"


def test_correctness_matching():
    assert is_correct("#### 42", "42")
    assert is_correct("the answer is 42.", "42")
    assert not is_correct("#### 41", "42")


def test_format_detection():
    assert has_format("...\n#### 7")
    assert not has_format("答案是 7")
