#!/usr/bin/env python3
"""配对比较两次评测结果，给出差值的 bootstrap 置信区间。

为什么需要
----------
149 道题、pass@1 只有 10% 左右的量级，肉眼看到的 "+1.8pt" 很可能只是噪声。
这个脚本按题目配对（同一批题、同样的采样数），对差值做 bootstrap，
给出 95% 区间与"方向反转的概率"，避免把噪声写成结论。

用法
----
    python scripts/compare_runs.py results/sft10-1.5b results/base-1.5b-full
    python scripts/compare_runs.py results/grpo-1.5b results/sft10-1.5b --n-boot 20000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def load_rates(result_dir: str | Path) -> dict[str, float]:
    path = Path(result_dir) / "pass_rates.json"
    if not path.exists():
        raise SystemExit(f"找不到 {path}（先跑 eval.baseline）")
    return json.loads(path.read_text(encoding="utf-8"))


def paired_bootstrap(
    a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0
) -> tuple[float, float, float, float]:
    """返回 (差值均值, 2.5% 分位, 97.5% 分位, 方向反转概率)。"""
    if len(a) != len(b) or not a:
        raise ValueError("两组样本必须等长且非空")
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    mean = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boots.append(total / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    # 方向反转：差值本为正却采到 <=0 的比例（反之亦然）；均值为 0 时无方向
    if mean == 0:
        reverse = 0.5
    else:
        reverse = sum(1 for value in boots if (value <= 0) == (mean > 0)) / n_boot
    return mean, lo, hi, reverse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="配对比较两次评测")
    parser.add_argument("a", help="实验组结果目录（含 pass_rates.json）")
    parser.add_argument("b", help="对照组结果目录")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args(argv)

    rates_a = load_rates(args.a)
    rates_b = load_rates(args.b)
    common = sorted(set(rates_a) & set(rates_b))
    if not common:
        raise SystemExit("两组结果没有共同题目，无法配对比较")
    if len(common) < min(len(rates_a), len(rates_b)):
        print(f"[warn] 只有 {len(common)} 道共同题目，已按交集比较")

    a = [rates_a[task] for task in common]
    b = [rates_b[task] for task in common]
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    diff, lo, hi, reverse = paired_bootstrap(a, b, n_boot=args.n_boot)

    print(f"题目数（配对）  {len(common)}")
    print(f"A = {args.a}")
    print(f"    pass@1 = {mean_a:.4f}")
    print(f"B = {args.b}")
    print(f"    pass@1 = {mean_b:.4f}")
    print()
    print(f"差值 (A−B)      {diff:+.4f}")
    print(f"95% CI          [{lo:+.4f}, {hi:+.4f}]")
    print(f"方向反转概率    {reverse:.3f}")
    if lo > 0 or hi < 0:
        print("结论            区间不含 0，差异显著（95%）")
    else:
        print("结论            区间包含 0，**差异不显著**，不能当作结论")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
