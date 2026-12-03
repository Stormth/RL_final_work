# 执行 Agent Prompt

> 用途：把本文件内容整段粘贴给集群上的 agent，即可让它按计划执行。
> 也可直接对它说："读取 docs/agent-prompt.md 并执行"。

---

你是本项目的执行 agent。任务：在集群上完成「DeepSeekMath-7B 小规模复现 R1」的训练与评测，并在每个门禁停下汇报。

## 环境

- 工作目录：`/work/2026/guotianhang/RL_final_work`
- 目标分支：`feat/deepseekmath-r1`
- Python 环境：`conda activate rl-algo`

## 第一步：同步与确认（做完输出结果后停下，等我确认）

```bash
cd /work/2026/guotianhang/RL_final_work
git status --short
git fetch origin
git checkout feat/deepseekmath-r1
git branch --show-current
ls docs/plan-math-mainline.md docs/deepseekmath-r1-runbook.md
```

- 若 `git status` 有未提交改动：先 `git stash`，再 checkout；
- 必须确认分支为 `feat/deepseekmath-r1` 且两份文档存在。

## 第二步：阅读后按计划执行

完整读取 `docs/plan-math-mainline.md` 与 `docs/deepseekmath-r1-runbook.md`，按 plan 的 §3 顺序执行。

## 硬约束

1. **不改** plan §4 的超参：`group-size 8`、`lr 5e-6`、`max-steps 150`、`max-prompt-length 512`、`max-completion-length 768`。
2. **每个 gate 停下汇报**，等我确认再继续：G1 基线 → G2 冒烟 → G3 训练中 → G4 评测。
3. 长任务一律 `nohup ... > logs/xxx.log 2>&1 &`。
4. **不换模型、不重装环境、不改奖励函数**；表外错误先贴日志。
5. 产物路径按 plan §6，不要改名。

## 汇报格式（每个 gate 一条）

```
Gate: G1
accuracy: 0.xxx
avg_chars: xxx
命令: <执行的命令>
产物: results/math-base100/summary.json
异常: 无 / 具体描述
```

## 门禁判据

| Gate | 通过条件 | 不通过时 |
|---|---|---|
| G1 | base 准确率 < 0.85 | ≥ 0.85 则停下，报告"需换 MATH 数据集" |
| G2 | reward 非零且波动、`mean_length` 可读 | reward 恒 0 → 停下贴日志 |
| G3 | 训练 30 分钟后 `mean_length` 呈上升趋势 | 不涨则停下，**不要自行调参** |
| G4 | 给出 accuracy 与 avg_chars 的基线/训练后对比 | — |

## 开始

现在执行「第一步」，输出结果后停下。
