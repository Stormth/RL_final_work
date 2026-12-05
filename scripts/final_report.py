#!/usr/bin/env python3
"""汇总 800 题最终评测，生成 results/math15-final/{summary.json,report.md}。"""

from __future__ import annotations

import json
import math
from pathlib import Path

BASE = Path("results/math15base-base800")
GRPO = Path("results/math15-len-grpo800")
OUT = Path("results/math15-final")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def summary(path: Path) -> dict:
    file = path / "summary.json"
    return json.load(file.open(encoding="utf-8")) if file.exists() else {}


def mcnemar(bo: int, go: int) -> float:
    m = bo + go
    if m == 0:
        return 1.0
    p = sum(math.comb(m, k) for k in range(0, min(bo, go) + 1)) / 2**m * 2
    return min(p, 1.0)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b = load_jsonl(BASE / "samples.jsonl")
    g = load_jsonl(GRPO / "samples.jsonl")
    n = min(len(b), len(g))
    result: dict = {"n": n}

    if n == 0:
        print("[错误] 评测 sample 缺失，无法汇总")
        return 1

    b, g = b[:n], g[:n]
    ab = sum(r["correct"] for r in b) / n
    ag = sum(r["correct"] for r in g) / n
    cb = sum(r["chars"] for r in b) / n
    cg = sum(r["chars"] for r in g) / n
    both = sum(x["correct"] and y["correct"] for x, y in zip(b, g))
    bo = sum(x["correct"] and not y["correct"] for x, y in zip(b, g))
    go = sum((not x["correct"]) and y["correct"] for x, y in zip(b, g))
    deltas = [y["chars"] - x["chars"] for x, y in zip(b, g)]
    p = mcnemar(bo, go)

    result.update(
        {
            "base_accuracy": round(ab, 4),
            "grpo_accuracy": round(ag, 4),
            "accuracy_delta_pt": round((ag - ab) * 100, 2),
            "base_avg_chars": round(cb, 1),
            "grpo_avg_chars": round(cg, 1),
            "avg_chars_delta_pct": round((cg / cb - 1) * 100, 2),
            "paired_both": both,
            "paired_base_only": bo,
            "paired_grpo_only": go,
            "paired_net": go - bo,
            "mcnemar_p": round(p, 4),
            "chars_median_delta": sorted(deltas)[n // 2],
            "chars_grew_ratio": round(sum(1 for d in deltas if d > 10) / n, 3),
            "base_summary": summary(BASE),
            "grpo_summary": summary(GRPO),
        }
    )
    (OUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    verdict = "显著" if p < 0.05 else "不显著"
    length_ok = cg / cb >= 1.5
    lines = [
        "# MATH 最终评测（800 题）：base vs GRPO+长度奖励",
        "",
        "模型：Qwen2.5-Math-1.5B（全参微调），GRPO 150 步，长度奖励 0.2/3000。",
        "",
        "| 指标 | base | GRPO | 变化 |",
        "|---|---|---|---|",
        f"| accuracy | {ab:.3f} | {ag:.3f} | {(ag-ab)*100:+.1f}pt |",
        f"| avg_chars | {cb:.1f} | {cg:.1f} | {(cg/cb-1)*100:+.1f}% |",
        "",
        f"- 配对（n={n}）：both={both}，base 独有={bo}，GRPO 独有={go}，净 {go-bo:+d}",
        f"- McNemar 精确检验：p={p:.4f} → 准确率提升 **{verdict}**",
        f"- 长度：中位变化 {sorted(deltas)[n//2]:+.0f} 字符，仅 {sum(1 for d in deltas if d > 10)}/{n} 题变长",
        f"- 是否达到 R1 的 1.5× 长度目标：{'是' if length_ok else '否'}（{cg/cb:.2f}×）",
        "",
        "## 结论",
    ]
    if ag > ab and p < 0.05:
        lines.append("- 准确率提升显著；长度" + ("同步增长。" if length_ok else "未同步增长。"))
    elif ag > ab:
        lines.append("- 准确率有正向趋势但未达显著；长度" + ("同步增长。" if length_ok else "未同步增长。"))
    else:
        lines.append("- 准确率无提升；长度" + ("增长。" if length_ok else "未增长。"))
    lines += [
        "",
        "> 详细逐题结果见 results/math15base-base800/samples.jsonl 与 results/math15-len-grpo800/samples.jsonl",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
