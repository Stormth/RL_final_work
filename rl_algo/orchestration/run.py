"""训练与评测 CLI。

训练（学一张 Q 表）：
    python -m rl_algo.orchestration.run --mode train \
        --data data/processed_full/train.jsonl --model ./models/qwen1.5b \
        --episodes 1500 --out outputs/orch/qtable.json

评测（同一批题上比较三种策略）：
    python -m rl_algo.orchestration.run --mode eval \
        --data data/processed_full/test.jsonl --model ./models/qwen1.5b \
        --policies fixed random qlearning --qtable outputs/orch/qtable.json \
        --out results/orch
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from rl_algo.data.fetch import load_jsonl
from rl_algo.orchestration.env import ACTIONS, ToolChainEnv
from rl_algo.orchestration.llm import BaseLLM, FakeLLM, LocalLLM
from rl_algo.orchestration.policies import Policy, build_policy, warm_start_qtable


def _make_llm(args: argparse.Namespace) -> BaseLLM:
    if args.fake:
        return FakeLLM([], default="```python\nclass Solution:\n    pass\n```")
    return LocalLLM(args.model, device=args.device)


def run_episode(env: ToolChainEnv, policy: Policy, *, learn: bool = False) -> dict[str, Any]:
    state = env.reset()
    policy.reset()
    total_reward = 0.0
    trace: list[dict[str, Any]] = []
    while not env.done:
        action = policy.act(state, env)
        next_state, reward, done, info = env.step(action)
        if learn:
            policy.observe(state, action, reward, next_state, done)
        total_reward += reward
        trace.append(
            {
                "action": info.action,
                "verdict": info.tool.verdict,
                "pass_ratio": info.tool.pass_ratio,
                "llm_calls": info.llm_calls,
                "steps_used": info.steps_used,
            }
        )
        state = next_state
    return {
        "task_id": env.problem["task_id"],
        "difficulty": env.problem.get("difficulty"),
        "success": env.success,
        "reward": round(total_reward, 4),
        "llm_calls": env.llm_calls,
        "steps": env.steps_used,
        "trace": trace,
    }


def train(args: argparse.Namespace) -> int:
    problems = load_jsonl(args.data)
    if args.limit:
        problems = problems[: args.limit]
    llm = _make_llm(args)
    policy = build_policy("qlearning", ToolChainEnv.state_size(), seed=args.seed)
    policy.alpha = args.alpha
    if args.warm_start:
        warm_start_qtable(policy, epsilon=args.warm_epsilon)
        print(f"已用规则策略热启动 Q 表（ε={policy.epsilon}）", flush=True)

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    started = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as handle:
        for episode in range(args.episodes):
            problem = rng.choice(problems)
            env = ToolChainEnv(
                problem, llm, budget=args.budget, lam=args.lam, temperature=args.temperature
            )
            record = run_episode(env, policy, learn=True)
            record["episode"] = episode
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            policy.decay(args.epsilon_decay)
            if (episode + 1) % args.log_every == 0:
                handle.flush()
                print(
                    f"episode {episode + 1}/{args.episodes} "
                    f"success={record['success']} calls={record['llm_calls']} "
                    f"eps={policy.epsilon:.3f} elapsed={time.perf_counter() - started:.0f}s",
                    flush=True,
                )

    policy.save(out_dir / "qtable.json")
    print(f"Q 表已保存: {out_dir / 'qtable.json'}")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    problems = load_jsonl(args.data)
    if args.limit:
        problems = problems[: args.limit]
    llm = _make_llm(args)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"problems": len(problems), "budget": args.budget, "policies": {}}

    for name in args.policies:
        policy = build_policy(
            name,
            ToolChainEnv.state_size(),
            seed=args.seed,
            qtable=args.qtable if name == "qlearning" else None,
            script=args.script if name == "fixed" else None,
        )
        records = []
        started = time.perf_counter()
        print(f"[{name}] 开始评测 {len(problems)} 题（budget={args.budget}）", flush=True)
        for index, problem in enumerate(problems, start=1):
            env = ToolChainEnv(problem, llm, budget=args.budget, lam=args.lam, temperature=args.temperature)
            records.append(run_episode(env, policy))
            if index % args.log_every == 0 or index == len(problems):
                done = sum(1 for record in records if record["success"])
                calls = sum(record["llm_calls"] for record in records) / index
                eta = (time.perf_counter() - started) / index * (len(problems) - index)
                print(
                    f"[{name}] {index}/{len(problems)} ac={done / index:.3f} "
                    f"calls={calls:.2f} elapsed={time.perf_counter() - started:.0f}s "
                    f"eta={eta:.0f}s",
                    flush=True,
                )
        successes = sum(1 for record in records if record["success"])
        summary["policies"][name] = {
            "ac_rate": round(successes / len(records), 4),
            "avg_calls": round(sum(r["llm_calls"] for r in records) / len(records), 2),
            "avg_steps": round(sum(r["steps"] for r in records) / len(records), 2),
            "seconds": round(time.perf_counter() - started, 1),
        }
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{name}: {summary['policies'][name]}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="编排层 RL：训练与评测")
    parser.add_argument("--mode", choices=["train", "eval"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="outputs/orch")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fake", action="store_true", help="用假模型跑通链路（不加载权重）")
    # train 专用
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--warm-start", action="store_true", help="用规则策略初始化 Q 表")
    parser.add_argument("--warm-epsilon", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.2, help="Q-learning 学习率")
    # eval 专用
    parser.add_argument("--policies", nargs="+", default=["fixed", "random", "qlearning"])
    parser.add_argument("--qtable", default=None)
    parser.add_argument(
        "--script",
        default=None,
        help="固定脚本的动作序列，逗号分隔。默认 run_public,fuzz,fix,submit；"
        "传 submit 即为「只提交一次」的基线",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.data).exists():
        print(f"[错误] 找不到数据: {args.data}")
        return 2
    return train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
