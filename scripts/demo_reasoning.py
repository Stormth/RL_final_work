#!/usr/bin/env python3
"""演示 Qwen2.5-1.5B 的数学推理过程：对比 base 与 GRPO 训练后模型。

用法（单卡即可，默认贪心解码、流式打印）：

    # 默认对比 base 与训练后模型（题目 #45：base 答错、GRPO 答对）
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py

    # 指定 data/math/test.jsonl 中的题目序号
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --index 77

    # 只演示训练后模型 / 只演示 base
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --only grpo
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --only base

    # 自定义题目
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py \
        --question "What is the value of 2^10?" --gold 1024

    # 采样（非贪心），并限制长度
    CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --temperature 0.7 --max-new-tokens 768
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_algo.math_task import (  # noqa: E402
    build_math_prompt,
    extract_answer,
    has_format,
    is_correct,
)

DEFAULT_TEST = ROOT / "data/math/test.jsonl"
DEFAULT_BASE = ROOT / "models/qwen2.5-1.5b-instruct"
DEFAULT_GRPO = ROOT / "outputs/qwen15i-len1.0-300"


def load_case(args: argparse.Namespace) -> dict:
    if args.question:
        return {
            "task_id": "custom",
            "question": args.question,
            "gold": args.gold or "",
            "prompt": build_math_prompt(args.question, has_chat_template=True),
        }
    path = Path(args.data)
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index == args.index:
                return json.loads(line)
    raise SystemExit(f"找不到第 {args.index} 题：{path}")


def prompt_to_text(tokenizer, prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    return "\n\n".join(str(item.get("content", "")) for item in prompt) + "\n"


def load_model(path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, *, max_new_tokens: int, temperature: float, stream: bool):
    import torch
    from transformers import TextIteratorStreamer

    text = prompt_to_text(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        gen_kwargs.update(temperature=temperature, top_p=0.95)

    started = time.time()
    if stream:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        error: list[BaseException] = []

        def _run() -> None:
            try:
                with torch.no_grad():
                    model.generate(**inputs, **gen_kwargs)
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        thread = threading.Thread(target=_run)
        thread.start()
        chunks: list[str] = []
        for piece in streamer:
            print(piece, end="", flush=True)
            chunks.append(piece)
        thread.join()
        if error:
            raise error[0]
        output = "".join(chunks)
    else:
        with torch.no_grad():
            ids = model.generate(**inputs, **gen_kwargs)
        output = tokenizer.decode(
            ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
    elapsed = time.time() - started
    return output.strip(), elapsed


def summarize(output: str, tokenizer, gold: str) -> dict:
    answer = extract_answer(output)
    return {
        "chars": len(output),
        "tokens": len(tokenizer.encode(output, add_special_tokens=False)),
        "answer": answer,
        "correct": is_correct(output, gold) if gold else None,
        "format": has_format(output),
    }


def run_one(label: str, path: str, case: dict, args: argparse.Namespace) -> dict | None:
    if not Path(path).exists():
        print(f"[{label}] 模型不存在：{path}，跳过")
        return None
    print(f"\n{'=' * 70}")
    print(f"[{label}] {path}")
    print("=" * 70, flush=True)
    model, tokenizer = load_model(path)
    try:
        output, elapsed = generate(
            model,
            tokenizer,
            case["prompt"],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stream=args.stream,
        )
    finally:
        del model
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    stats = summarize(output, tokenizer, str(case.get("gold", "")))
    print(f"\n{'-' * 70}")
    print(
        f"字符数: {stats['chars']} | token 数: {stats['tokens']} | "
        f"抽取答案: {stats['answer']!r} | 正确: {stats['correct']} | "
        f"格式(带有 ####/\\boxed): {stats['format']} | 用时: {elapsed:.1f}s"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="演示 Qwen2.5-1.5B 数学推理过程")
    parser.add_argument("--index", type=int, default=45, help="data/math/test.jsonl 题号（默认 45）")
    parser.add_argument("--data", default=str(DEFAULT_TEST))
    parser.add_argument("--question", default=None, help="自定义题目（覆盖 --index）")
    parser.add_argument("--gold", default=None, help="自定义题目的标准答案")
    parser.add_argument("--base", default=str(DEFAULT_BASE))
    parser.add_argument("--model", default=str(DEFAULT_GRPO), help="训练后模型路径")
    parser.add_argument(
        "--only",
        choices=["compare", "base", "grpo"],
        default="compare",
        help="compare=对比 base 与训练后；base/grpo=只跑一个",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 为贪心解码（与评测一致）")
    parser.add_argument("--no-stream", action="store_true", help="关闭流式输出")
    args = parser.parse_args(argv)
    args.stream = not args.no_stream

    case = load_case(args)
    print("=" * 70)
    print(f"题目 [{case['task_id']}]: {case['question']}")
    print(f"标准答案: {case.get('gold', '')}")
    print(f"解码: temperature={args.temperature}  max_new_tokens={args.max_new_tokens}")
    print("=" * 70)

    results: dict[str, dict | None] = {}
    if args.only in ("compare", "base"):
        results["base"] = run_one("Base 模型", args.base, case, args)
    if args.only in ("compare", "grpo"):
        results["grpo"] = run_one("GRPO 训练后", args.model, case, args)

    if "base" in results and results.get("base") and results.get("grpo"):
        b, g = results["base"], results["grpo"]
        print(f"\n{'=' * 70}")
        print("对比总结")
        print("=" * 70)
        delta_pct = (g["chars"] / b["chars"] - 1) * 100 if b["chars"] else 0.0
        print(f"{'':10s}{'base':>12s}{'GRPO':>12s}")
        print(f"{'正确':10s}{str(b['correct']):>12s}{str(g['correct']):>12s}")
        print(f"{'字符数':10s}{b['chars']:>12d}{g['chars']:>12d}  ({delta_pct:+.1f}%)")
        print(f"{'token数':10s}{b['tokens']:>12d}{g['tokens']:>12d}")
        print(f"{'答案':10s}{str(b['answer']):>12s}{str(g['answer']):>12s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
