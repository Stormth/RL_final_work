#!/usr/bin/env python3
"""从完整题库里按固定种子抽样一个评测子集（用于提升统计功效）。

为什么可以这样做
----------------
`single` / `fixed` / `heuristic` 三种策略**不涉及任何训练**，因此不存在
"用测试集调参"的泄漏问题；把评测集扩大只是提高估计精度。
唯一必须留在 held-out 上的是 Q-learning（它用训练集学习）。

用法：
    python scripts/make_eval_subset.py --data data/processed_full/train.jsonl \
        --test data/processed_full/test.jsonl --n 500 --out data/eval500.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """按难度分层抽样，保证 Easy/Medium 比例与总体一致。"""
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("difficulty"))].append(row)

    total = len(rows)
    picked: list[dict] = []
    for difficulty, items in buckets.items():
        quota = max(1, round(n * len(items) / total))
        rng.shuffle(items)
        picked.extend(items[:quota])
    rng.shuffle(picked)
    return picked[:n]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="抽样评测子集")
    parser.add_argument("--data", default="data/processed_full/train.jsonl")
    parser.add_argument("--test", default="data/processed_full/test.jsonl")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="data/eval500.jsonl")
    args = parser.parse_args(argv)

    rows = load(Path(args.data)) + load(Path(args.test))
    picked = stratified_sample(rows, args.n, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in picked:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: dict[str, int] = defaultdict(int)
    for row in picked:
        counts[str(row.get("difficulty"))] += 1
    print(f"从 {len(rows)} 题中抽取 {len(picked)} 题（seed={args.seed}）→ {out}")
    print(f"难度分布: {dict(counts)}")
    print("提示：Q-learning 只能用 data/processed_full/test.jsonl 评测，其余策略无此限制。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
