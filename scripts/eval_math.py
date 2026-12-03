#!/usr/bin/env python3
"""评测数学任务：生成 → 抽答案 → 与标准答案比对。

    python scripts/eval_math.py --data data/math/test.jsonl \
        --model ./models/deepseekmath-7b --limit 200 --out results/math-base

    # 评测训练后的 LoRA
    python scripts/eval_math.py --data data/math/test.jsonl \
        --model ./models/deepseekmath-7b --adapter outputs/r1-grpo \
        --limit 200 --out results/math-grpo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_algo.data.fetch import load_jsonl  # noqa: E402
from rl_algo.math_task import has_format, is_correct  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="数学任务评测")
    parser.add_argument("--data", default="data/math/test.jsonl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--out", default="results/math")
    args = parser.parse_args(argv)

    records = load_jsonl(args.data)[: args.limit]
    if not records:
        print(f"[错误] 数据为空: {args.data}", file=sys.stderr)
        return 2

    from rl_algo.orchestration.llm import LocalLLM

    llm = LocalLLM(args.model)
    if args.adapter:
        from peft import PeftModel

        print(f"加载 adapter: {args.adapter}", flush=True)
        llm.model = PeftModel.from_pretrained(llm.model, args.adapter).merge_and_unload()
        llm.model.eval()

    rows = []
    started = time.perf_counter()
    for index, record in enumerate(records, start=1):
        raw = llm.chat(
            record["prompt"], temperature=args.temperature, max_new_tokens=args.max_new_tokens
        )
        rows.append(
            {
                "task_id": record["task_id"],
                "gold": record["gold"],
                "correct": is_correct(raw, record["gold"]),
                "has_format": has_format(raw),
                "chars": len(raw),
                "output": raw[:400],
            }
        )
        if index % 25 == 0 or index == len(records):
            acc = sum(1 for row in rows if row["correct"]) / index
            avg_chars = sum(row["chars"] for row in rows) / index
            elapsed = time.perf_counter() - started
            print(
                f"{index}/{len(records)} acc={acc:.3f} avg_chars={avg_chars:.0f} "
                f"elapsed={elapsed:.0f}s eta={elapsed / index * (len(records) - index):.0f}s",
                flush=True,
            )

    total = len(rows)
    summary = {
        "problems": total,
        "accuracy": round(sum(1 for row in rows if row["correct"]) / total, 4),
        "format_rate": round(sum(1 for row in rows if row["has_format"]) / total, 4),
        "avg_chars": round(sum(row["chars"] for row in rows) / total, 1),
        "temperature": args.temperature,
        "seconds": round(time.perf_counter() - started, 1),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
