#!/usr/bin/env python3
"""分析编排层的评测轨迹：工具到底有没有用。

    python scripts/analyze_orchestration.py results/route-b/fixed.jsonl
    python scripts/analyze_orchestration.py results/route-b-single/submit.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分析编排层轨迹")
    parser.add_argument("traces", nargs="+", help="一个或多个 *.jsonl 轨迹文件")
    args = parser.parse_args(argv)

    for raw in args.traces:
        path = Path(raw)
        if not path.exists():
            print(f"[跳过] 找不到 {path}")
            continue
        records = load(path)
        if not records:
            print(f"[跳过] {path} 为空")
            continue

        n = len(records)
        success = sum(1 for r in records if r["success"])
        calls = sum(r["llm_calls"] for r in records) / n
        steps = sum(r["steps"] for r in records) / n

        # 动作 × 判定 矩阵
        matrix: dict[str, Counter] = defaultdict(Counter)
        for record in records:
            for step in record["trace"]:
                matrix[step["action"]][step["verdict"]] += 1

        # 每个工具被调用后，"当前代码"能否通过公开/自造测试
        fuzz_total = sum(matrix["fuzz"].values())
        fuzz_invalid = matrix["fuzz"].get("NA", 0)
        fix_total = sum(matrix["fix"].values())

        print("=" * 62)
        print(f"{path.name}   episodes={n}")
        print("-" * 62)
        print(f"AC 率        {success / n:.3f}")
        print(f"平均 LLM 调用 {calls:.2f}")
        print(f"平均步数      {steps:.2f}")
        print(f"fuzz 无效率   {fuzz_invalid / max(fuzz_total, 1):.2f}  ({fuzz_invalid}/{fuzz_total})")
        print(f"fix 后公开通过 {matrix['fix'].get('AC', 0) / max(fix_total, 1):.2f}  (n={fix_total})")
        print("-" * 62)
        print("动作 → 判定分布")
        for action in ("submit", "run_public", "fuzz", "fix"):
            if action not in matrix:
                continue
            dist = ", ".join(f"{k}={v}" for k, v in matrix[action].most_common())
            print(f"  {action:<10} {dist}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
