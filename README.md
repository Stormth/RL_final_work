# RL_final_work · 执行反馈驱动的代码修复强化学习

强化学习课程设计。用**隐藏测试作为可验证奖励**，对代码模型做 LoRA + GRPO 训练，目标是让模型在算法题上写对代码，并弄清「RL 到底能在什么条件下带来增益」。

> 汇报：半个月后。工作时间：一周。
> 当前阶段：**主线实验已完成，结论为负结果；项目转入两条并行探索路线**（见下文）。

---

## 一、已完成的工作（2026-12-01）

| 模块 | 内容 | 状态 |
|---|---|---|
| 环境层 | 子进程沙箱（超时/内存/输出截断）、逐 assert 判定（AC/WA/RE/TLE/CE + 部分通过率）、提示词模板 | ✅ 51 项离线单测 |
| 数据层 | LeetCodeDataset 2641 题 → 清洗 1806 题 → 训练 1657 / 测试 149（时间切分 `2024-01`） | ✅ |
| 评测层 | pass@k 无偏估计、判定分布、分难度、配对 bootstrap 显著性 | ✅ |
| 训练层 | SFT 冷启动、GRPO（LoRA，单卡 48GB） | ✅ 可运行 |
| 报告 | 方法 / 实验设置 / 主结果 / 失败分析 / 复现 | ✅ 初稿见 `docs/实验报告.md` |

### 关键结果（149 道 2024 年题，8 条采样）

| 组 | pass@1 | pass@8 | Easy | Medium |
|---|---|---|---|---|
| base 1.5B | 0.0864 | 0.2483 | — | — |
| SFT 1.5B（lr 1e-4） | 0.1040 | 0.2349 | — | — |
| GRPO 1.5B（ckpt-50） | 0.1091 | 0.2819 | — | — |
| **base 7B** | **0.3297** | 0.5436 | 0.5859 | 0.2079 |
| **GRPO 7B** | 0.3171 | 0.5436 | 0.5365 | 0.2129 |

**结论**：规模效应（+24.3pt）远大于 RL 效应（≤1.3pt，全部落在置信区间内）。证据指向**优化压力不足**（训练末端 KL ≈ 0.0008、仅 0.58 轮），而非方法失效。

**这构成了本项目的基线章节**：为什么不能指望小模型靠 RL 自己变强。

---

## 二、两条并行探索路线

两条路线**互不依赖**，可以分给两个人同时做。各自独立的目录、日志、分支，互不干扰。

| | 路线 A：推理能力 | 路线 B：编排层 RL |
|---|---|---|
| 核心问题 | 模型能不能被"教会推理"？ | 把学习放在调度层，能不能提升？ |
| 依赖模型能力 | 是（打不过就失败） | **否**（与模型能力解耦） |
| 预计工时 | 1.5 天 | 2 天 |
| 硬件 | 7B 训练需 48GB（A6000） | 1.5B 推理，4090 即可 |
| 出现正结果概率 | ~40% | ~85% |
| 适合谁 | 想碰"推理涌现"这类热点 | 想做一个"必然有差异"的实验 |

### 路线 A：用 RL 激发推理能力（mini-R1）

**假设**：模型的推理能力来自预训练，RL 只能激发。若提示级 CoT 已能提升通过率，说明潜质存在，两阶段配方（CoT 冷启动 + RLVR）才值得投入。

**A0（30 分钟，先做这个）**判定性实验：

```bash
python -m rl_algo.eval.baseline --data data/processed_full/test.jsonl \
    --model ./models/qwen7b --samples 8 --batch-size 1 \
    --max-new-tokens 1536 --cot --out results/base-7b-cot
```

对比 `results/base-7b-full`（0.3297）：

| 结果 | 判断 | 动作 |
|---|---|---|
| pass@1 ≥ 0.40 | 潜质存在 | 继续 A1–A3 |
| +1~3pt 但 avg_tokens 明显变长 | 会"想"但想得没用 | 只做 A1–A2（SFT），不指望 RL |
| 基本不动 | **无潜质，路线 A 终止** | 转路线 B |

**A1（1.5h）拒绝采样生成 CoT 轨迹**：对 1657 道训练题，用 CoT 提示每题采 2 条，保留通过隐藏测试的轨迹（预期 ~1000 条），存为 `data/cot_train.jsonl`。

**A2（0.5h）SFT 冷启动**：在上述轨迹上做 1 轮 LoRA SFT（复用 `rl_algo/train/sft.py`），目的是教会"长推理 + 代码块"的格式与长度。

**A3（3h）GRPO**：`--max-completion-length 1536 --max-steps 300 --lr 5e-5`，奖励仍只有对错。

**成功判据（必须同时满足）**：

1. 训练中 `completions/mean_length` 从 ~100 增长到 **400+**；
2. 同期 `reward` 同步上升（只涨长度不涨 reward = 无效推理）；
3. 测试集 pass@1 ≥ 0.36（相对 base 7B +3pt 且 bootstrap 显著）。

**风险**：7B GRPO 需 48GB；集群共享、抢卡；轨迹生成慢。**若 A0 不达标，立即止损，不要投入 A1–A3。**

### 路线 B：编排层 RL（不训练模型）

**假设**：模型的单次能力有限，但"什么时候该多花一次调用去对拍/重写"是可以学的。把学习放在**调度层**，与模型能力解耦。

**B1（0.5 天）实现 4 个工具**（复用 `rl_algo/env`）：

| 动作 | 做什么 | 返回信号 |
|---|---|---|
| `submit` | 跑全部隐藏测试 | 仅 AC / WA（不暴露失败用例） |
| `run_public` | 跑 2~3 个公开样例 | 首个失败样例 |
| `fuzz` | LLM 生成随机输入，与参考解对拍 | 反例 + 通过率 |
| `fix` | 把反例喂回模型，要求最小改动 | 新代码 + 新判定 |

**B2（0.5 天）ToolChainEnv**：状态 = 难度 / 已用步数 / 上次判定 / fuzz 通过率 / 是否重写过；预算 `T=8`；奖励 = `1(AC) − λ·调用次数`。

**B3（0.5 天）策略对照**：固定脚本（不断言试错）vs 均匀随机 vs 表格 Q-learning；同 149 题、同样的平均调用预算。

**B4（0.5 天）评测**：主指标是**同等平均调用数下的 pass@1**（成本-成功率 Pareto），不是单点通过率。

**已实现（B1–B3，64 项单测通过）**，代码在 `rl_algo/orchestration/`：

```bash
# ① 先验证工具链本身有效（不训练，1 小时）——固定脚本 vs 只提交一次
python -m rl_algo.orchestration.run --mode eval \
    --data data/processed_full/test.jsonl --model ./models/qwen1.5b \
    --policies fixed --budget 8 --out results/route-b-sanity

# ② 训练 Q 表（1500 episode）
python -m rl_algo.orchestration.run --mode train \
    --data data/processed_full/train.jsonl --model ./models/qwen1.5b \
    --episodes 1500 --budget 8 --out outputs/orchestration

# ③ 同批题上比较三种策略
python -m rl_algo.orchestration.run --mode eval \
    --data data/processed_full/test.jsonl --model ./models/qwen1.5b \
    --policies fixed random qlearning \
    --qtable outputs/orchestration/qtable.json --out results/route-b
```

动作与奖励：`submit`（只回 AC/WA，不暴露用例）/ `run_public`（公开样例）/ `fuzz`（模型造测试，参考解验证）/ `fix`（改代码，仅公开样例验证）。奖励 = 终局 AC +1，每次 LLM 调用扣 λ。

**成功判据**：

1. 表格 Q-learning 的 AC 率 ≥ 固定脚本（在 `avg_calls ≤ 固定脚本` 的约束下）；
2. 学到的策略可解释（例如「RE 之后倾向 fix、WA 且规模大时倾向 fuzz」）。

**先跑 ① 再训练**：如果固定脚本连"只提交一次"都打不过，说明工具链没设计好，训 Q 表是白费。

**风险**：LLM 生成随机测试的可用率（需用参考解验证）；提示词调试耗时。

---

## 三、协作约定

| 项 | 约定 |
|---|---|
| 分支 | `feat/route-a`、`feat/route-b`，各自 rebase，不互相合并到 `main` 之前 |
| 目录 | `outputs/route-a/`、`outputs/route-b/`；`results/route-a-*`、`results/route-b-*` |
| 日志 | `logs/route-a-*.log`、`logs/route-b-*.log`，每条命令带 `nohup ... > logs/xxx.log 2>&1 &` |
| GPU | A 用 A6000（48GB，7B 训练）；B 用 4090（24GB，1.5B 推理） |
| 数据 | `data/processed_full/` 只读，不要重建覆盖；新数据放 `data/route-a/`、`data/route-b/` |
| 同步 | 每天 15 分钟：各自贴 `summary.json` 的关键数字 + 阻塞点 |
| 止损 | A0 不达标 → A 终止；B 在 B2 完成后若"固定脚本 vs 随机"都无差异 → 检查工具本身是否有效 |

---

## 四、快速开始

```bash
git clone https://github.com/Stormth/RL_final_work.git
cd RL_final_work
conda create -n rl-algo python=3.11 -y && conda activate rl-algo
pip install -e ".[dev]"            # 环境层零依赖，可先跑单测
pytest                             # 51 项

python scripts/prepare_data.py --raw data/leetcode_full.jsonl.gz --out data/processed_full
python scripts/selftest.py --split test --n 8      # 参考解必须 AC、坏解必须失败
python -m rl_algo.eval.baseline --data data/processed_full/test.jsonl \
    --model ./models/qwen1.5b --samples 8 --out results/base-1.5b-full
```

模型权重不随仓库分发（`models/` 已 gitignore），需自行下载：

```bash
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download as d; \
print(d('Qwen/Qwen2.5-Coder-7B-Instruct', local_dir='models/qwen7b'))"
```

---

## 五、目录

```
.
├── docs/
│   ├── 课程设计方案.md      # v2 方案（含附录 A：编排层 RL 的原始设计）
│   ├── 实验报告.md          # 报告初稿（主线负结果）
│   └── figs/                # 结果图
├── rl_algo/
│   ├── env/                 # sandbox.py / judge.py / prompts.py
│   ├── data/                # fetch.py / prepare.py
│   ├── eval/                # metrics.py / baseline.py
│   └── train/               # sft.py / rewards.py / grpo_single_turn.py
├── scripts/                 # fetch_all / prepare_data / selftest / compare_runs
├── data/leetcode_full.jsonl.gz   # 完整题库（2641 题，11MB）
└── tests/                   # 51 项离线单测
```

---

## 六、硬件与常见问题

### 显存

| 任务 | 1.5B | 7B |
|---|---|---|
| 评测（bf16） | 4–6 GB | 18–22 GB |
| LoRA SFT | 8–12 GB | 22–28 GB |
| GRPO（G=8） | 12–18 GB | 30–40 GB |

### 集群三个坑

1. **HF 不通**：`export HF_ENDPOINT=https://hf-mirror.com`；`HF_HOME` 必须指到可写目录（集群默认指到只读共享缓存）。
2. **共享节点抢卡**：起任务前 `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`，挑空卡；长任务用 `tmux` 或 `nohup`。
3. **数据在 `/work` 共享盘**：换节点不用拷贝，但进程不会跟着走。

---

## 七、相关方法

[GRPO](https://arxiv.org/abs/2402.03300) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [AlphaCodium](https://github.com/Codium-ai/AlphaCodium) · [LiveCodeBench](https://github.com/janhq/LiveCodeBench) · [LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset) · [TRL](https://github.com/huggingface/trl)

## 许可证

待定。
