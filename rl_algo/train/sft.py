"""SFT 冷启动：用参考解做监督微调，为 GRPO 提供一个"会写、写对"的起点。

为什么需要
----------
1.5B 裸模型的 pass@1 只有 ~9%，GRPO 的 group 里约一半全是错解 → 优势恒为 0 → 没有梯度。
SFT 把分布拉到"能写对"的区域，是最便宜、最稳的冷启动方式；同时它也是报告里最强的基线。

用法
----
    # 只校验数据（不需要 GPU、不需要 torch）
    python -m rl_algo.train.sft --data data/processed/train.jsonl --check-data

    # 训练 + 合并成完整模型（合并后 baseline.py 可直接 --model 指向它）
    python -m rl_algo.train.sft --data data/processed/train.jsonl \
        --model ./models/qwen1.5b --output outputs/sft --epochs 1 --merge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rl_algo.data.fetch import load_jsonl
from rl_algo.env.prompts import extract_code
from rl_algo.train._compat import drop_unsupported

REQUIRED = ("task_id", "prompt", "completion")


def validate_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """过滤掉无法用于 SFT 的样本（纯函数，便于单测）。"""
    kept: list[dict[str, Any]] = []
    problems: list[str] = []
    for record in records:
        missing = [key for key in REQUIRED if not record.get(key)]
        if missing:
            problems.append(f"{record.get('task_id', '?')}: 缺字段 {missing}")
            continue
        raw = str(record["completion"])
        code = extract_code(raw)
        if not code and "```" not in raw:
            # 没有围栏时整段当作代码；有围栏但内容为空，视为无效样本
            code = raw.strip()
        if not code:
            problems.append(f"{record['task_id']}: 参考解为空")
            continue
        record = dict(record, _code=code)
        kept.append(record)
    return kept, problems


def check_data(args: argparse.Namespace) -> int:
    records = load_jsonl(args.data)
    kept, problems = validate_records(records)
    print(f"共 {len(records)} 条，可用于 SFT {len(kept)} 条")
    if problems:
        print(f"跳过 {len(problems)} 条，前 5 条：")
        for line in problems[:5]:
            print(f"  - {line}")
    lengths = [len(str(r["_code"])) for r in kept]
    if lengths:
        lengths.sort()
        print(
            "参考解字符数："
            f"min={lengths[0]} p50={lengths[len(lengths) // 2]} max={lengths[-1]}"
        )
    sample = kept[0] if kept else None
    if sample:
        print("\n--- 样本预览 ---")
        print("prompt 最后一条消息：", str(sample["prompt"][-1]["content"])[-200:])
        print("完成（前 200 字）：", sample["_code"][:200])
    return 0 if kept else 1


def _build_example(record: dict[str, Any], tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    prompt_text = tokenizer.apply_chat_template(
        record["prompt"], tokenize=False, add_generation_prompt=True
    )
    completion = record["_code"].strip() + tokenizer.eos_token
    full_ids = tokenizer(prompt_text + completion, truncation=True, max_length=max_length)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    labels = list(full_ids)
    mask_until = min(len(prompt_ids), len(labels))
    labels[:mask_until] = [-100] * mask_until
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class _Collator:
    """右侧 padding；labels 用 -100 填充，不计入损失。"""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        width = max(len(feature["input_ids"]) for feature in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad = width - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [self.pad_token_id] * pad)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad)
            batch["labels"].append(feature["labels"] + [-100] * pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def train(args: argparse.Namespace) -> int:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover
        print(f"缺少训练依赖: {exc}\n请先 pip install -e '.[train]'", file=sys.stderr)
        return 2

    records, problems = validate_records(load_jsonl(args.data))
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("没有可用样本", file=sys.stderr)
        return 2
    print(f"训练样本 {len(records)} 条（跳过 {len(problems)} 条）")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = [_build_example(record, tokenizer, args.max_length) for record in records]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    model.print_trainable_parameters()

    desired = {
        "output_dir": args.output,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "bf16": True,
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "gradient_checkpointing": True,
        "seed": args.seed,
    }
    training_args = TrainingArguments(**drop_unsupported(TrainingArguments, desired, label="TrainingArguments"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=_Collator(tokenizer.pad_token_id),
    )
    trainer.train()

    adapter_dir = Path(args.output) / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"LoRA adapter 已保存: {adapter_dir}")

    if args.merge:
        merged_dir = Path(args.output + "-merged")
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"合并后的完整模型: {merged_dir}")
        print(f"评测：python -m rl_algo.eval.baseline --model {merged_dir} ...")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SFT 冷启动（参考解监督微调）")
    parser.add_argument("--data", default="data/processed/train.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--output", default="outputs/sft")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge", action="store_true", help="训练后合并成完整模型，便于直接评测")
    parser.add_argument("--check-data", action="store_true", help="只校验数据，不需要 GPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.data).exists():
        print(f"[错误] 找不到数据集: {args.data}", file=sys.stderr)
        return 2
    return check_data(args) if args.check_data else train(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
