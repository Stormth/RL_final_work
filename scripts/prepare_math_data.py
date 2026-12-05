#!/usr/bin/env python3
"""准备数学推理数据（GSM8K / MATH），输出统一的 jsonl。

    python scripts/prepare_math_data.py --dataset gsm8k --out data/math
    python scripts/prepare_math_data.py --dataset gsm8k --no-chat   # base 模型用纯文本

输出字段：task_id / prompt / gold / question
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_algo.math_task import build_math_prompt, extract_answer  # noqa: E402

BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
HASHED = re.compile(r"####\s*(.+)")


def _gold_gsm8k(answer: str) -> str:
    match = HASHED.search(answer)
    return match.group(1).strip() if match else extract_answer(answer)


def _gold_math(solution: str) -> str:
    match = BOXED.search(solution)
    return match.group(1).strip() if match else extract_answer(solution)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="准备数学训练/评测数据")
    parser.add_argument("--dataset", choices=["gsm8k", "math"], default="gsm8k")
    parser.add_argument("--out", default="data/math")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-chat", action="store_true", help="基座无 chat template 时用纯文本")
    parser.add_argument("--no-cot", action="store_true", help="去掉 'Let's think step by step'，降低初始输出长度")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError:
        print("需要 datasets：pip install -e '.[train]'", file=sys.stderr)
        return 2

    if args.dataset == "gsm8k":
        raw = load_dataset("openai/gsm8k", "main")
        train_rows = [{"q": r["question"], "gold": _gold_gsm8k(r["answer"])} for r in raw["train"]]
        test_rows = [{"q": r["question"], "gold": _gold_gsm8k(r["answer"])} for r in raw["test"]]
    else:
        math_configs = [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ]
        train_rows = []
        test_rows = []
        for config in math_configs:
            raw = load_dataset("EleutherAI/hendrycks_math", config)
            train_rows += [{"q": r["problem"], "gold": _gold_math(r["solution"])} for r in raw["train"]]
            test_rows += [{"q": r["problem"], "gold": _gold_math(r["solution"])} for r in raw["test"]]

    if args.limit:
        train_rows = train_rows[: args.limit]
        test_rows = test_rows[: max(args.limit // 4, 50)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    has_chat = not args.no_chat

    for name, rows in (("train", train_rows), ("test", test_rows)):
        path = out / f"{name}.jsonl"
        kept = 0
        with path.open("w", encoding="utf-8") as handle:
            for index, row in enumerate(rows):
                gold = str(row["gold"]).strip()
                question = str(row["q"]).strip()
                if not gold or not question:
                    continue
                prompt = build_math_prompt(question, has_chat_template=has_chat)
                if args.no_cot and isinstance(prompt, str):
                    prompt = prompt.replace(" Let's think step by step.", "")
                handle.write(
                    json.dumps(
                        {
                            "task_id": f"{args.dataset}-{name}-{index}",
                            "question": question,
                            "gold": gold,
                            "prompt": prompt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
        print(f"{name}: {kept} 条 → {path}", flush=True)

    print(f"\n数据集: {args.dataset}，prompt 格式: {'chat messages' if has_chat else 'plain text'}")
    print("下一步：")
    print("  python scripts/eval_math.py --data data/math/test.jsonl --model <模型路径> --limit 200")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
