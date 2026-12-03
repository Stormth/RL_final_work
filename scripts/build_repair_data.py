#!/usr/bin/env python3
"""构造「代码修复」任务的数据集。

流程：对每道题让基座模型写一版 → 判题 → 只保留**没通过**的版本 →
把它们包装成「题目 + 错误代码 + 失败用例」的修复提示，参考解作为监督目标。

    # 训练集（约 40 分钟，7B）
    python scripts/build_repair_data.py --data data/processed_full/train.jsonl \
        --model ./models/qwen7b --samples 1 --out data/repair/train.jsonl

    # 测试集（每题采 2 条，保证有足够多的错误样本）
    python scripts/build_repair_data.py --data data/processed_full/test.jsonl \
        --model ./models/qwen7b --samples 2 --out data/repair/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_algo.data.fetch import load_jsonl  # noqa: E402
from rl_algo.env.judge import evaluate  # noqa: E402
from rl_algo.env.prompts import build_turn1, extract_code  # noqa: E402
from rl_algo.orchestration.llm import FakeLLM, LocalLLM  # noqa: E402
from rl_algo.repair import build_feedback, build_repair_messages  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构造代码修复数据集")
    parser.add_argument("--data", default="data/processed_full/train.jsonl")
    parser.add_argument("--model", default="./models/qwen7b")
    parser.add_argument("--out", default="data/repair/train.jsonl")
    parser.add_argument("--samples", type=int, default=1, help="每题生成几条候选")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--fake", action="store_true", help="用假模型验证数据格式")
    args = parser.parse_args(argv)

    records = load_jsonl(args.data)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print(f"[错误] 数据为空: {args.data}", file=sys.stderr)
        return 2

    llm = (
        FakeLLM([], default="```python\ndef solve(*args, **kwargs):\n    return None\n```")
        if args.fake
        else LocalLLM(args.model)
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    verdicts: Counter[str] = Counter()
    skipped = 0
    started = time.perf_counter()

    with out.open("w", encoding="utf-8") as handle:
        for index, problem in enumerate(records, start=1):
            for sample_idx in range(args.samples):
                raw = llm.chat(build_turn1(problem), temperature=args.temperature)
                code = extract_code(raw)
                if not code:
                    skipped += 1
                    continue
                result = evaluate(problem, code)
                if result["verdict"] == "AC":
                    skipped += 1
                    continue
                verdicts[result["verdict"]] += 1
                item = {
                    "task_id": f"{problem['task_id']}#{sample_idx}",
                    "problem_id": problem["task_id"],
                    "difficulty": problem.get("difficulty"),
                    "prompt": build_repair_messages(problem, code, build_feedback(result)),
                    "buggy_code": code,
                    "verdict": result["verdict"],
                    # 判题所需字段（GRPO 的奖励函数与评测脚本都依赖它们）
                    "test": problem["test"],
                    "entry_point": problem["entry_point"],
                    "preamble": problem.get("preamble", ""),
                    "completion": problem.get("completion", ""),
                }
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                kept += 1
            if index % args.log_every == 0:
                handle.flush()
                elapsed = time.perf_counter() - started
                print(
                    f"{index}/{len(records)} 保留 {kept} 条，跳过 {skipped} 条，"
                    f"已用 {elapsed:.0f}s，预计剩余 {elapsed / index * (len(records) - index):.0f}s",
                    flush=True,
                )

    print(f"\n完成：{kept} 条修复样本 → {out}")
    print(f"错误类型分布: {dict(verdicts)}")
    print(f"跳过（通过或无代码）: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
