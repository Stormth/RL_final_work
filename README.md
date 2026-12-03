# 小规模复现 R1 的推理涌现（DeepSeekMath-7B + GRPO）

> 课程设计 · 强化学习 · 2026-12
> **当前分支 `feat/deepseekmath-r1` = 数学主线。**
> `main` 分支保留代码题阶段的完整实验归档（负结果），作为本项目的附录 A。
>
> 状态：**D1（数据与基线）**，训练计划见 [plan-math-mainline.md](docs/plan-math-mainline.md)

---

## 这是什么

用 **GRPO + 纯规则奖励**，在 **GSM8K** 上训练 **DeepSeekMath-7B**，复现 R1 论文里最核心的可观测现象：

1. **推理长度随训练增长**（R1 的第一信号）；
2. **答案准确率随之提升**；
3. 与 base 模型对比，给出长度曲线与准确率曲线。

回答一个问题：**在小模型 + 单卡 + 一夜训练的条件下，R1 的"推理涌现"机制能不能复现？**

---

## 为什么从代码题换到数学题

这不是逃避，是三次尝试后的排除：

| 尝试 | 结果 |
|---|---|
| 代码题：GRPO 1.5B / 7B | 无显著提升（KL 0.0008，训练不到一轮） |
| 代码题：SFT 冷启动（3 次） | 训练集变好、测试集变差（过拟合） |
| 代码题：修复任务 SFT | 完全通过率 7% → 5%，更差 |

根因有两条，都指向数学题更合适：

- **奖励太稀疏**：代码题的 pass@1 只有 8.6%（1.5B）/ 33%（7B），组内经常全错，梯度为 0；
- **无可观测的中间信号**：代码题只能看"过没过"，看不到"推理是否变长/变深"。

数学题的答案是字符串比对，**零歧义、零延迟**；而且 R1 的核心现象（长度增长）在数学任务上才清晰可见。

完整的代码题实验数据见 `main` 分支的 README（附录 A）。

---

## 当前进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| D1 | 下载模型、准备 GSM8K、基线 100 题 | ⏳ 进行中 |
| D1 夜 | 冒烟 30 步 → 正式 150 步 | ⬜ |
| D2 | 评测 + ckpt 曲线 | ⬜ |
| D3–D4 | 报告（数学主线 + 代码附录） | ⬜ |

排期与门禁详见 [plan-math-mainline.md](docs/plan-math-mainline.md)。

---

## 快速开始

```bash
git clone -b feat/deepseekmath-r1 https://github.com/Stormth/RL_final_work.git
cd RL_final_work
conda create -n rl-algo python=3.11 -y && conda activate rl-algo
pip install -e ".[train]"
export HF_ENDPOINT=https://hf-mirror.com

# 1) 模型（15GB）
python -c "from huggingface_hub import snapshot_download as d; \
print(d('deepseek-ai/deepseek-math-7b-instruct', local_dir='models/deepseekmath-7b-instruct'))"

# 2) 数据（GSM8K）
python scripts/prepare_math_data.py --dataset gsm8k --out data/math

# 3) 基线（先确认有提升空间：准确率需 < 0.85）
python scripts/eval_math.py --data data/math/test.jsonl \
    --model ./models/deepseekmath-7b-instruct --limit 100 --out results/math-base100

# 4) 训练（150 步，约 5–6 小时）
python -m rl_algo.train.grpo_single_turn --task math \
    --data data/math/train.jsonl --model ./models/deepseekmath-7b-instruct \
    --output outputs/r1-grpo --group-size 8 --max-steps 150 --lr 5e-6 \
    --max-prompt-length 512 --max-completion-length 768 --save-steps 50

# 5) 评测
python scripts/eval_math.py --data data/math/test.jsonl \
    --model ./models/deepseekmath-7b-instruct --adapter outputs/r1-grpo \
    --limit 200 --out results/math-grpo
```

---

## 判据

| 指标 | 基线 | 目标 |
|---|---|---|
| 测试集准确率 | base | **≥ base + 3pt** |
| 平均输出长度 | base | **≥ 1.5×** |

三种结局都可写进报告：

- 长度涨 + 准确率涨 → 机制复现成功；
- 长度涨 + 准确率不动 → "学会了更长，但没更对"，需分析啰嗦化；
- 两者都不动 → 小规模 RL 不足以激发推理，需附 KL 与步数证据。

---

## 文档

| 文件 | 用途 |
|---|---|
| [docs/plan-math-mainline.md](docs/plan-math-mainline.md) | 四天计划、G1–G4 门禁、超参表、报告结构 |
| [docs/deepseekmath-r1-runbook.md](docs/deepseekmath-r1-runbook.md) | 逐条命令、时间估算、排错表 |
| [docs/agent-prompt.md](docs/agent-prompt.md) | 给执行 agent 的粘贴式 prompt |

---

## 目录

```
.
├── docs/
│   ├── plan-math-mainline.md          # 四天计划（执行依据）
│   ├── deepseekmath-r1-runbook.md     # 操作手册
│   ├── agent-prompt.md                # 执行 agent 的 prompt
│   ├── 实验报告.md                     # 报告初稿（代码题版本，待改写）
│   └── figs/                          # 代码题阶段的结果图
├── rl_algo/
│   ├── math_task.py                   # 答案抽取、归一化、规则奖励
│   ├── env/ · data/ · eval/ · train/  # 通用基础设施（判题、数据、训练）
│   ├── orchestration/                 # 调度层（代码题阶段的产物）
│   └── repair.py                      # 修复任务（代码题阶段的产物）
├── scripts/
│   ├── prepare_math_data.py           # GSM8K / MATH → jsonl
│   ├── eval_math.py                   # 准确率 + 平均输出长度
│   ├── grpo…（见 rl_algo/train）       # 训练入口
│   └── …                              # 代码题阶段的数据/评测脚本
└── tests/                             # 78 项离线单测
```

---

## 附录：代码题阶段的归档

`main` 分支记录了完整的代码题实验（模型层 GRPO/SFT、调度层 Q-learning、修复任务），
包括 5 组主结果、配对 bootstrap、失败诊断（KL 0.0008 / 0.58 轮训练 / 7 题行为变化）。

这些数据在报告里作为**附录 A**，用来证明"换题是排除后的选择，不是逃避"。
