#!/usr/bin/env python3
"""对比两个 eval 输出目录，生成 summary.json + report.md（含 McNemar）。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def load_summary(path: Path) -> dict:
    f = path / "summary.json"
    return json.load(f.open(encoding="utf-8")) if f.exists() else {}


def mcnemar(bo: int, go: int) -> float:
    m = bo + go
    if m == 0:
        return 1.0
    p = sum(math.comb(m, k) for k in range(0, min(bo, go) + 1)) / 2**m * 2
    return min(p, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--grpo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Base vs GRPO")
    ap.add_argument("--length-target", type=float, default=1.5)
    args = ap.parse_args()

    base_dir, grpo_dir, out = Path(args.base), Path(args.grpo), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b = load_jsonl(base_dir / "samples.jsonl")
    g = load_jsonl(grpo_dir / "samples.jsonl")
    n = min(len(b), len(g))
    if n == 0:
        (out / "report.md").write_text(
            f"# {args.title}\n\n评测未完成或样本缺失：base={len(b)} grpo={len(g)}\n",
            encoding="utf-8",
        )
        print("no samples; wrote failure report")
        return 1

    b, g = b[:n], g[:n]
    ab = sum(r["correct"] for r in b) / n
    ag = sum(r["correct"] for r in g) / n
    cb = sum(r["chars"] for r in b) / n
    cg = sum(r["chars"] for r in g) / n
    both = sum(x["correct"] and y["correct"] for x, y in zip(b, g))
    bo = sum(x["correct"] and not y["correct"] for x, y in zip(b, g))
    go = sum((not x["correct"]) and y["correct"] for x, y in zip(b, g))
    p = mcnemar(bo, go)
    deltas = [y["chars"] - x["chars"] for x, y in zip(b, g)]

    res = {
        "n": n,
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
        "mcnemar_p": round(p, 6),
        "chars_median_delta": sorted(deltas)[n // 2],
        "chars_grew_ratio": round(sum(1 for d in deltas if d > 10) / n, 3),
        "base_summary": load_summary(base_dir),
        "grpo_summary": load_summary(grpo_dir),
    }
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    length_ratio = cg / cb if cb else 0
    sig = "显著" if p < 0.05 else "不显著"
    length_ok = length_ratio >= args.length_target
    lines = [
        f"# {args.title}",
        "",
        "| 指标 | base | GRPO | 变化 |",
        "|---|---|---|---|",
        f"| accuracy | {ab:.3f} | {ag:.3f} | {(ag-ab)*100:+.1f}pt |",
        f"| avg_chars | {cb:.1f} | {cg:.1f} | {(cg/cb-1)*100:+.1f}% |",
        "",
        f"- 题数 n={n}",
        f"- 配对：both={both}，base 独有={bo}，GRPO 独有={go}，净 {go-bo:+d}",
        f"- McNemar 精确检验：p={p:.6f} → 准确率提升 **{sig}**",
        f"- 长度：中位变化 {sorted(deltas)[n//2]:+.0f} 字符，"
        f"{sum(1 for d in deltas if d > 10)}/{n} 题变长，比值 {length_ratio:.2f}× "
        f"（目标 {args.length_target:.1f}× → {'达标' if length_ok else '未达标'}）",
        "",
        "## 结论",
        f"- accuracy：{'提升' if ag > ab else '未提升'}（{(ag-ab)*100:+.1f}pt，{sig}）",
        f"- 长度：{'增长' if length_ok else '未达 1.5×'}（{length_ratio:.2f}×）",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
