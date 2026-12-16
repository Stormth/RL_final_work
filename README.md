# 小规模复现 R1 的推理涌现（DeepSeekMath-7B / Qwen2.5-Math-1.5B + GRPO）

> 课程设计 · 强化学习 · 2026-12
> **当前分支 `feat/deepseekmath-r1` = 数学主线。**
> `main` 分支保留代码题阶段的完整实验归档（负结果），作为本项目的附录 A。
>
> 状态：**实验与报告已完成（2026-12-05）**，全部结果见 [实验总报告](docs/math-r1-experiments-report.md) 与 [实验汇总](results/math15-final/all-experiments.md)

---

## 这是什么

用 **GRPO + 纯规则奖励**，在 **GSM8K / MATH** 上训练 **DeepSeekMath-7B（LoRA）** 与 **Qwen2.5-Math-1.5B（全参）**，复现 R1 论文里最核心的可观测现象：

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

## 实验进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| D1 | GSM8K 基线 / 冒烟 / 正式训练 | ✅ 完成（G3 长度不涨，停止） |
| D2 | MATH 7B LoRA 训练 + 评测 | ✅ 完成（+1.5pt，长度平） |
| D3 | 7B 全参 FSDP 显存探针 | ✅ 完成（可行，group=8 需 8 卡/微批） |
| D4 | 1.5B 全参 GRPO（无/0.2/1.0/2.5 长度奖励） | ✅ 完成 |
| D5 | 800 题最终评测 + 报告 + 结果归档 | ✅ 完成 |

---

## 实验结果（全部实验）

> 指标：MATH 测试集 `accuracy` 与 `avg_chars`（贪心解码）。详细分析见 [实验总报告](docs/math-r1-experiments-report.md)。

### 评测结果总表

| # | 配置 | 题数 | base acc | 训练后 acc | Δacc | base chars | 训练后 chars | Δchars |
|---|---|---|---|---|---|---|---|---|
| 1 | 7B LoRA，MATH | 200 | 0.670 | 0.685 | +1.5pt | 682.2 | 698.0 | +2.3% |
| 2 | 1.5B 全参，无长度奖励 | 100 | 0.350 | 0.380 | +3.0pt | 1080.9 | 1067.0 | −1.3% |
| 3 | **1.5B 全参，长度奖励 0.2/3000** | **800** | **0.405** | **0.475** | **+7.0pt** | 1064.5 | 1063.4 | −0.1% |
| 3b | 长度 0.2/3000 | 300 | 0.420 | 0.460 | +4.0pt | 1018.4 | 1061.0 | +4.2% |
| 3c | 长度 0.2/3000 | 100 | 0.350 | 0.400 | +5.0pt | 1080.9 | 1178.8 | +9.1% |
| 4 | 1.5B 全参，长度奖励 1.0/4000 | 300 | 0.420 | 0.440 | +2.0pt | 1018.4 | 1054.7 | +3.6% |
| 5 | 1.5B 全参，长度奖励 2.5/5000 + 短提示 + 1024 上限 | 300 | 0.460 | 0.470 | +1.0pt | 1019.8 | 1020.0 | +0.0% |

补充基线：
- GSM8K + DeepSeekMath-7B：基线 **0.82 / 465.3 chars**；训练 50 步长度不涨，按门禁停止。
- Qwen2.5-Math-1.5B-Instruct：**0.88 / 1117 chars**（>0.85 天花板，改用基座）。
- Qwen2.5-Math-1.5B 基座：100 题 0.35 / 1080.9；300 题 0.42 / 1018.4；800 题 **0.405 / 1064.5**。

### Qwen2.5-1.5B-Instruct 全参（2026-12-11 增补）

换用通用 instruct 模型后，长度开始明显上升：

| 配置 | 题数 | base acc | 训练后 acc | Δacc | base chars | 训练后 chars | Δchars |
|---|---|---|---|---|---|---|---|
| 长度 0.2/3000 | 300 | 0.6867 | 0.6867 | +0.0pt | 1058.6 | 1163.3 | +9.9% |
| **长度 0.6/3000** | **300** | 0.6867 | 0.7067 | +2.0pt | 1058.6 | 1186.3 | **+12.1%** |
| **长度 0.6/3000** | **800** | **0.6663** | **0.7063** | **+4.0pt** | 1073.4 | 1193.9 | **+11.2%** |
| **长度 1.0/5000，300 步，completion 1024** | **800** | **0.6663** | **0.7113** | **+4.5pt** | 1073.4 | 1288.7 | **+20.1%** |
| 长度 2.0/6000，500 步，completion 1280 | 800 | 0.6663 | 0.6675 | +0.1pt | 1073.4 | 1440.0 | **+34.2%** |

- 长度 0.6（800）：配对净 +32，McNemar **p=0.0152（显著）**；长度 **1.11×**（中位 +93 字符，528/800 题变长）。
- 长度 1.0 + 300 步（800）：配对净 +36，McNemar **p=0.0071（显著）**；长度 **1.20×**（中位 **+182 字符**，606/800 题变长）。
- 长度 2.0 + 500 步（800）：配对净 +1，McNemar **p=1.0（不显著）**；长度 **1.34×**（中位 **+319 字符**，701/800 题变长）——长度上去了，准确率没涨。

#### 长度-准确率权衡

| 配置 | 步数 | 训练长度（首10%→尾10%） | 评测 Δacc | 评测 Δchars | 比值 |
|---|---|---|---|---|---|
| 长度 0.2/3000 | 150 | 574.9 → 498.8（−13%） | +0.0pt（n=300） | +9.9% | 1.10× |
| 长度 0.6/3000 | 150 | 582.0 → 513.2（−12%） | +4.0pt（p=0.015） | +11.2% | 1.11× |
| 长度 1.0/5000 | 300 | 575.2 → 605.1（+5%） | **+4.5pt（p=0.007）** | +20.1% | 1.20× |
| 长度 2.0/6000 | 500 | 599.5 → 691.3（+15%） | +0.1pt（p=1.0） | **+34.2%** | **1.34×** |

**结论：长度随奖励/步数单调上升（1.10×→1.34×），准确率先升后降（峰值 +4.5pt 在 1.0/300 步）。当前奖励下"更长"和"更准"不能同时拿到；1.34× 仍低于 1.5× 目标。**

### 统计显著性（McNemar 精确检验）

| 配置 | 净提升题数 | p 值 | 判定 |
|---|---|---|---|
| 长度 0.2，800 题 | +56（99 vs 43） | **< 1e-4** | **显著** |
| 长度 0.2，300 题 | +12（30 vs 18） | 0.111 | 趋势 |
| 长度 0.2，100 题 | +5（8 vs 3） | 0.227 | 不显著 |
| 长度 1.0，300 题 | +6 | 0.345 | 不显著 |
| 长度 2.5，300 题 | +3 | 0.749 | 不显著 |
| 7B LoRA，200 题 | +3 | 0.607 | 不显著 |
| **Qwen2.5-1.5B-Instruct 长度 0.6，800 题** | **+32（98 vs 66）** | **0.0152** | **显著** |
| **Qwen2.5-1.5B-Instruct 长度 1.0 + 300 步，800 题** | **+36（103 vs 67）** | **0.0071** | **显著** |

### 训练曲线（mean_length 为 token，首尾 10% 窗口均值）

| 配置 | 步数 | mean_length | reward | clipped |
|---|---|---|---|---|
| 7B LoRA GSM8K | 50 | 219.6 → 152.1 | 0.775 → 0.930 | 0.00 |
| 7B LoRA MATH | 150 | 409.6 → 292.4（−29%） | 0.292 → 0.422 | 0.07 |
| 1.5B 无长度奖励 | 150 | 472.4 → 461.3（−2%） | 0.337 → 0.513 | 0.18 |
| 1.5B 长度 0.2 | 150 | 484.5 → 442.9（−9%） | 0.413 → 0.600 | 0.18 |
| 1.5B 长度 1.0 | 150 | 518.0 → 461.4（−11%） | 0.626 → 0.780 | 0.19 |
| 1.5B 长度 2.5 + 1024 | 150 | 590.1 → 529.7（−10%） | 1.105 → 1.212 | 0.16 |

所有 1.5B 配置 `reward_std>0` 的步数：无长度奖励 132/150，其余 **150/150**（GRPO 组内信号健康）。

### 结论

1. **准确率提升可复现且显著**：Qwen2.5-Math 基座 800 题 **+7.0pt（p<1e-4）**；Qwen2.5-1.5B-Instruct 800 题 **+4.5pt（p=0.007，长度 1.0/300 步）**。
2. **长度部分复现**：通用 instruct 模型上，长度随奖励/步数单调上升 **+9.9% → +11.2% → +20.1% → +34.2%（1.34×）**；最长配置 701/800 题变长（中位 +319 字符），但仍未到 1.5×。
3. **长度-准确率权衡**：准确率峰值在长度 1.0/300 步（+4.5pt、1.20×）；继续加到 2.0/500 步，长度 1.34× 但准确率回落到 +0.1pt（p=1.0）——"更长但没更准"。
4. **模型选择比奖励权重更关键**：通用 instruct 模型的长度提升明显大于 math 专用基座。
5. 当前 TRL 默认 `loss_type=dapo` 已消除长度归一化偏置，长度不涨不是 loss 选择问题。

> 一句话：**RL 能显著提准确率，也能把输出拉长到 1.34×，但两者尚未同时实现；R1 机制被部分复现。**

---

## 实验启示（Lessons Learned）

做了 GSM8K/7B LoRA、MATH/7B LoRA、1.5B 全参、四档长度奖励、300/500 步、FSDP 探针等一整套实验后，可迁移的规律如下。

### 1. 最核心的三条

**① 奖励方差 > 奖励函数设计。**
GRPO 的梯度来自组内相对优势；一组 8 条全对/全错时 advantage=0，奖励再精巧也没用。GSM8K 上 7B instruct 基线 0.82，26/50 步 `reward_std=0`，怎么训都不动；换成 0.35–0.66 的模型后，150/150 步有方差，准确率才涨得动。**先找模型能力边界上的题，再谈奖励。**

**② 模型的初始行为决定"能不能涌现"。**
同样加长度奖励：Math 专用基座初始已 ~1000 字符，没有增长空间，长度死活不涨；通用 instruct 模型才出现 +9.9% → +11.2% → +20.1% → +34.2% 的增长。R1 的长度涌现前提是 base 模型**本来写得短**。**初始分布比超参更关键。**

**③ 长度是结果，不是可直接优化的目标。**
直接奖励长度，得到的是"更长但不更对"：len2.0/500 步把长度拉到 1.34×，准确率却从 +4.5pt 掉回 +0.1pt。真正该奖励的是**正确的长推理**（过程/步骤奖励），长度应是"做对难题"的副产品。

### 2. 关于"复现 R1"

- **准确率可以稳定复现**：+7.0pt（Math 基座，p<1e-4）、+4.5pt（Instruct，p=0.007）。
- **长度只能部分复现**：最好 1.34×，且与准确率互斥；没有配置同时达到 1.5× 和显著准确率提升。
- 更准确的表述是：**"小规模 RL 能提升正确率，但 R1 式长度涌现是脆弱的、有代价的"**，而不是二元的"复现/没复现"。

### 3. 实验方法上的教训

- **样本量决定结论**：同一配置 100 题 +5pt、300 题 +4pt、800 题 +7pt；小样本的"提升"很容易是噪声。必须配对检验（McNemar）+ 足够 n。
- **训练指标和评测指标会背离**：多轮训练 `mean_length` 是平的，评测 `avg_chars` 却 +10~20%；训练采样（temperature 0.9）与评测贪心解码不同，两个都要看。
- **奖励和格式要先对齐**：`####` vs `\boxed{}` 让格式奖励整整失效一轮（format_rate=0）。训练前应做"奖励自检"（随机样本跑一遍奖励函数）。
- **全参 ≠ 一定更好，但 1.5B 全参确实比 7B LoRA 更有效**；7B 全参在 48G 卡上必须 FSDP + 微批，工程成本陡增。

### 4. 工程与可观测性

- TRL 版本差异会"静默改变实验"：默认 `loss_type=dapo`、`max_prompt_length` 被忽略、指标不打印；必须核对实际生效配置。
- 共享集群上，长任务要 `setsid/nohup` + 状态文件 + 自动评测/报告，否则 SSH 一断就前功尽弃。
- 训练指标在 `trainer_state.json` 里，别只盯 stdout。

### 5. 如果继续，优先级

1. **难度课程/数据筛选**：只保留组内通过率 0.2–0.8 的题（信号最稳）。
2. **过程奖励**：奖励中间步骤/方程，而不是总长度。
3. **换真正"短初始输出"的 base 模型**，给长度涌现留空间。
4. **多 seed + 500–1000 题评测**，把 +4.5pt 这类结论钉死。
5. 长度目标做成"预算/课程"（逐步放宽 `max_completion`），而不是一次性加大奖励权重。

> **一句话：** RL 的有效性首先取决于"题目难度是否落在模型能力边界"和"奖励是否与模型行为对齐"，而不是奖励函数有多花哨；长度涌现是正确性提升在合适初始模型上的副产品，强行奖励长度只会换来啰嗦。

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

### 实际最佳配置（1.5B 全参，800 题 +7pt）

```bash
# 1) 下载基座 + 准备 MATH 数据（纯文本 prompt）
python -c "from huggingface_hub import snapshot_download as d; \
print(d('Qwen/Qwen2.5-Math-1.5B', local_dir='models/qwen2.5-math-1.5b'))"
python scripts/prepare_math_data.py --dataset math --no-chat --out data/math-base

# 2) 全参 GRPO 150 步（长度奖励 0.2/3000，代码中已默认）
python -m rl_algo.train.grpo_single_turn --task math \
    --data data/math-base/train.jsonl --model ./models/qwen2.5-math-1.5b \
    --output outputs/r1-15b-len-grpo --full-ft \
    --group-size 8 --max-steps 150 --lr 5e-6 \
    --max-prompt-length 512 --max-completion-length 768 --save-steps 50

# 3) 800 题评测（base vs GRPO）
bash scripts/run_final_eval.sh
```

> 说明：长度奖励在 `rl_algo/math_task.py` 的 `math_rewards()` 中；论文式对照可把 `length_bonus` 权重改为 0。

### 演示 1.5B 的推理过程

`scripts/demo_reasoning.py` 会流式打印模型推理过程，并对比 base 与 GRPO 训练后的答案/长度：

```bash
# 默认：题目 #45（base 答错、GRPO 答对）
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py

# 指定题号 / 自定义题目
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --index 77
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py \
    --question "What is 2^10?" --gold 1024

# 只看训练后模型 / 采样 / 关闭流式
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --only grpo
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --temperature 0.7 --max-new-tokens 768
CUDA_VISIBLE_DEVICES=0 python scripts/demo_reasoning.py --no-stream
```

默认对比 `models/qwen2.5-1.5b-instruct` 与 `outputs/qwen15i-len1.0-300`，输出每题的正确性、字符数、token 数、抽取答案与格式判别。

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
| [docs/math-r1-experiments-report.md](docs/math-r1-experiments-report.md) | **实验总报告**：方法、全部结果、显著性、分析、复现命令 |
| [results/math15-final/all-experiments.md](results/math15-final/all-experiments.md) | 全部实验汇总表 |
| [results/math15-final/report.md](results/math15-final/report.md) | 800 题最终对比报告 |
| [results/math15-final/curves/](results/math15-final/curves/) | 各配置训练曲线 CSV |
| [results/math15-final-snapshot-20261205-v2.tar.gz](results/math15-final-snapshot-20261205-v2.tar.gz) | 结果快照（逐题样本、日志、代码 diff） |
| [docs/plan-math-mainline.md](docs/plan-math-mainline.md) | 四天计划、G1–G4 门禁、超参表、报告结构 |
| [docs/deepseekmath-r1-runbook.md](docs/deepseekmath-r1-runbook.md) | 逐条命令、时间估算、排错表 |
| [docs/agent-prompt.md](docs/agent-prompt.md) | 给执行 agent 的粘贴式 prompt |

---

## 目录

```
.
├── docs/
│   ├── math-r1-experiments-report.md  # 实验总报告（本分支主报告）
│   ├── plan-math-mainline.md          # 四天计划（执行依据）
│   ├── deepseekmath-r1-runbook.md     # 操作手册
│   ├── agent-prompt.md                # 执行 agent 的 prompt
│   ├── 实验报告.md                     # 报告初稿（代码题版本）
│   └── figs/                          # 代码题阶段的结果图
├── results/math15-final/              # 全部实验 summary、曲线、快照说明
├── rl_algo/
│   ├── math_task.py                   # 答案抽取、归一化、规则奖励
│   ├── env/ · data/ · eval/ · train/  # 通用基础设施（判题、数据、训练）
│   ├── orchestration/                 # 调度层（代码题阶段的产物）
│   └── repair.py                      # 修复任务（代码题阶段的产物）
├── scripts/
│   ├── prepare_math_data.py           # GSM8K / MATH → jsonl（支持 --no-chat / --no-cot）
│   ├── eval_math.py                   # 准确率 + 平均输出长度
│   ├── demo_reasoning.py              # 流式演示 1.5B 推理过程（base vs GRPO）
│   ├── run_final_eval.sh              # 800 题自动评测流水线
│   ├── final_report.py                # 自动汇总 + McNemar 报告
│   ├── grpo…（见 rl_algo/train）       # 训练入口（支持 --full-ft）
│   └── …                              # 代码题阶段的数据/评测脚本
└── tests/                             # 78 项离线单测
```

---

## 附录：代码题阶段的归档

`main` 分支记录了完整的代码题实验（模型层 GRPO/SFT、调度层 Q-learning、修复任务），
包括 5 组主结果、配对 bootstrap、失败诊断（KL 0.0008 / 0.58 轮训练 / 7 题行为变化）。

这些数据在报告里作为**附录 A**，用来证明"换题是排除后的选择，不是逃避"。
