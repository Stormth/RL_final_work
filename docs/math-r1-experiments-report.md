# 小规模复现 R1：数学推理 RL 实验总报告

> 分支：`feat/deepseekmath-r1`
> 日期：2026-12-05（2026-12-11 增补换模型实验）
> 硬件：8 × NVIDIA RTX A6000 (48GB)，共享集群
> 环境：conda `rl-algo`，torch 2.15，transformers 5.24，trl 1.18，peft 0.22

---

## 0. 摘要（TL;DR）

我们在 MATH / GSM8K 上做了从 7B LoRA 到 1.5B 全参的一整套 GRPO 实验，目标是复现 R1 的两个可观测现象：**推理长度增长** 与 **准确率提升**。

**结论：**

1. **准确率提升可以复现且显著。** Qwen2.5-Math-1.5B 基座 + 全参 150 步 + 长度 0.2，800 题 **0.405 → 0.475（+7.0pt，p<1e-4）**；Qwen2.5-1.5B-Instruct 全参 300 步 + 长度 1.0，800 题 **0.6663 → 0.7113（+4.5pt，p=0.007）**。
2. **"长度涌现"部分复现。** 通用 instruct 模型上，评测长度随长度奖励/训练步数单调上升：**+9.9% → +11.2% → +20.1% → +34.2%（1.34×）**；训练长度也在 300/500 步配置下转为上升（+5% / +15%）。但仍未达到 1.5× 目标。
3. **长度与准确率存在权衡。** 准确率峰值在长度 1.0/300 步（+4.5pt、1.20×）；继续加大到 2.0/500 步，长度升到 1.34×，准确率回落到 +0.1pt（p=1.0）——"学会更长，但没有更准"。
4. 当前 TRL 默认 `loss_type=dapo` 已消除长度归一化偏置，因此"换 loss 让长度涨"不是缺失环节。

一句话：**RL 能显著提准确率，也能把输出拉长到 1.34×，但两者尚未同时实现；R1 机制被部分复现。**

---

## 1. 目标与验收标准

| 指标 | 基线 | 目标 |
|---|---|---|
| 测试集准确率 | base 模型 | ≥ base + 3pt |
| 平均输出长度 | base 模型 | ≥ 1.5× |
| 训练 reward | 初始 | 全程上升趋势 |

允许的结论形态：长度涨+准确率涨（机制复现）；长度涨+准确率不动（学会啰嗦）；两者都不动（小规模 RL 不足）。

---

## 2. 方法

### 2.1 数据

| 数据集 | 训练 | 测试 | 来源 |
|---|---|---|---|
| GSM8K | 7,473 | 1,319 | `openai/gsm8k` |
| MATH | 7,498 | 5,000 | `EleutherAI/hendrycks_math`（7 个子学科拼接） |

数据准备脚本 `scripts/prepare_math_data.py`：
- 支持 `--no-chat`（基座模型纯文本 prompt）；
- 支持 `--no-cot`（去掉 "Let's think step by step."，用于缩短初始输出）；
- 输出字段：`task_id / question / gold / prompt`。

> 修复：当前 `datasets` 版本中 `EleutherAI/hendrycks_math` 没有 `all` 配置，脚本改为遍历 7 个 config 并拼接。

### 2.2 模型

| 模型 | 用途 | 参数 |
|---|---|---|
| `deepseek-ai/deepseek-math-7b-instruct` | 7B LoRA GRPO | 7B |
| `Qwen/Qwen2.5-Math-1.5B-Instruct` | 1.5B 基线（天花板测试） | 1.5B |
| `Qwen/Qwen2.5-Math-1.5B` | 1.5B 全参 GRPO 主实验 | 1.5B |

### 2.3 算法与奖励

GRPO（TRL `GRPOTrainer`），规则奖励，无 reward model：

```
reward = correctness (0/1)
       + format_bonus  (0.2，命中 #### 或 \boxed{})
       + length_bonus  (w × min(chars / cap, 1.0))
```

长度奖励经过三档消融：

| 版本 | 权重 w | 上限 cap | 说明 |
|---|---|---|---|
| L0 | 0 | — | 无长度奖励 |
| L0.2 | 0.2 | 3000 | 主实验/最佳 |
| L1.0 | 1.0 | 4000 | 强奖励 |
| L2.5 | 2.5 | 5000 | 强奖励 + 1024 completion 上限 + 短提示 |

### 2.4 代码改动

1. `rl_algo/train/grpo_single_turn.py`：新增 `--full-ft`，禁用 LoRA，支持全参微调。
2. `rl_algo/math_task.py`：`has_format` 兼容 `\boxed{}`（原先只认 `####`，导致格式奖励恒 0）；`math_rewards` 新增流程长度奖励。
3. `scripts/prepare_math_data.py`：MATH 多 config 拼接；新增 `--no-cot`。
4. `scripts/run_final_eval.sh`、`scripts/final_report.py`：800 题自动评测与报告流水线。

---

## 3. 实验时间线

### 阶段 0：GSM8K + DeepSeekMath-7B LoRA

- 基线 100 题：**accuracy 0.82，avg_chars 465.3**（< 0.85，通过 G1）。
- 冒烟 30 步：reward 非零波动，mean_length 可读。
- 正式训练：**30 分钟后长度不涨**（50 步内 219.6→152.1 token），按门禁停止。
- 观察：GSM8K 对 instruct 模型过易，50 步中 26 步 `reward_std=0`（组内全对）。

### 阶段 1：MATH + DeepSeekMath-7B LoRA

- 基线：100 题 **0.66 / 701.4 chars**；200 题 **0.67 / 682.2 chars**。
- 训练：50 步时长度无趋势被停；随后完整跑 150 步。
- 训练曲线：长度 409.6→292.4 token（−29%），reward 0.292→0.422，clipped 0.07。
- 评测（200 题）：

| 指标 | base | GRPO 150 步 | 变化 |
|---|---|---|---|
| accuracy | 0.670 | 0.685 | +1.5pt（p=0.607） |
| avg_chars | 682.2 | 698.0 | +2.3% |

结论：7B LoRA 下准确率与长度均无显著变化。

### 阶段 2：7B 全参 FSDP 可行性探针（4×A6000）

不训练，仅测一序列前向+反向+Adam：

| batch × seq | 峰值 reserved/卡 | 结果 |
|---|---|---|
| 1 × 1024 | 23.2 GB | ✅ |
| 2 × 1024 | 25–28 GB | ✅ |
| 4 × 1024 | 38.8 GB | ✅ |
| 8 × 1024 | — | ❌ OOM |
| 8 × 768 | 46.9 / 47.4 GB | ⚠️ 无余量 |

单步前向+反向约 13.5s。结论：7B 全参可行，但 group=8 需 8 卡或 micro-batch ≤4。

### 阶段 3：1.5B 全参 GRPO

#### 3.1 instruct 版天花板测试
- Qwen2.5-Math-1.5B-Instruct 基线：**0.88 / 1117 chars**（> 0.85），无法用于验证提升 → 换基座。

#### 3.2 基座模型
- Qwen2.5-Math-1.5B 基线：100 题 **0.35 / 1080.9**，300 题 **0.42 / 1018.4**，800 题 **0.405 / 1064.5**。
- 全参单卡显存约 36–37 GB，150 步约 1–1.5h。

---

## 4. 结果总表

### 4.1 评测结果

| # | 配置 | 题数 | base acc | 训练后 acc | Δacc | base chars | 训练后 chars | Δchars |
|---|---|---|---|---|---|---|---|---|
| 1 | 7B LoRA，MATH | 200 | 0.670 | 0.685 | +1.5pt | 682.2 | 698.0 | +2.3% |
| 2 | 1.5B 全参，无长度奖励 | 100 | 0.350 | 0.380 | +3.0pt | 1080.9 | 1067.0 | −1.3% |
| 3 | **1.5B 全参，长度 0.2/3000** | **800** | **0.405** | **0.475** | **+7.0pt** | 1064.5 | 1063.4 | −0.1% |
| 3b | 长度 0.2/3000 | 300 | 0.420 | 0.460 | +4.0pt | 1018.4 | 1061.0 | +4.2% |
| 3c | 长度 0.2/3000 | 100 | 0.350 | 0.400 | +5.0pt | 1080.9 | 1178.8 | +9.1% |
| 4 | 1.5B 全参，长度 1.0/4000 | 300 | 0.420 | 0.440 | +2.0pt | 1018.4 | 1054.7 | +3.6% |
| 5 | 1.5B 全参，长度 2.5/5000 + 短提示 + 1024 上限 | 300 | 0.460 | 0.470 | +1.0pt | 1019.8 | 1020.0 | +0.0% |

> 注：#5 使用 `--no-cot` 短提示数据，其余使用带 CoT 的 prompt。

### 4.2 统计显著性（McNemar 精确检验）

| 配置 | 净提升题数 | p 值 | 判定 |
|---|---|---|---|
| 长度 0.2，800 题 | +56（99 vs 43） | **< 1e-4** | **显著** |
| 长度 0.2，300 题 | +12（30 vs 18） | 0.111 | 趋势 |
| 长度 0.2，100 题 | +5（8 vs 3） | 0.227 | 不显著 |
| 长度 1.0，300 题 | +6 | 0.345 | 不显著 |
| 长度 2.5，300 题 | +3 | 0.749 | 不显著 |
| 7B LoRA，200 题 | +3 | 0.607 | 不显著 |

### 4.3 训练曲线（mean_length 为 token，首尾 10% 窗口均值）

| 配置 | 步数 | mean_length | reward | clipped |
|---|---|---|---|---|
| 7B LoRA GSM8K | 50 | 219.6 → 152.1 | 0.775 → 0.930 | 0.00 |
| 7B LoRA MATH | 150 | 409.6 → 292.4（−29%） | 0.292 → 0.422 | 0.07 |
| 1.5B 无长度奖励 | 150 | 472.4 → 461.3（−2%） | 0.337 → 0.513 | 0.18 |
| 1.5B 长度 0.2 | 150 | 484.5 → 442.9（−9%） | 0.413 → 0.600 | 0.18 |
| 1.5B 长度 1.0 | 150 | 518.0 → 461.4（−11%） | 0.626 → 0.780 | 0.19 |
| 1.5B 长度 2.5 + 1024 | 150 | 590.1 → 529.7（−10%） | 1.105 → 1.212 | 0.16 |

所有 1.5B 配置的 `reward_std>0` 步数：无长度奖励 132/150，其余 **150/150** —— GRPO 组内信号健康，问题不在信号稀疏。

### 4.4 增补（2026-12-11）：Qwen2.5-1.5B-Instruct 全参

换用**通用 instruct 模型**（非 math 专用）后，基线 0.67 有空间，长度也开始明显上升。配置：全参 GRPO、150 步、group 8、lr 5e-6、completion 768、chat prompt。

| 配置 | 题数 | base acc | 训练后 acc | Δacc | base chars | 训练后 chars | Δchars |
|---|---|---|---|---|---|---|---|
| 长度 0.2/3000 | 300 | 0.6867 | 0.6867 | +0.0pt | 1058.6 | 1163.3 | +9.9% |
| **长度 0.6/3000** | **300** | 0.6867 | 0.7067 | +2.0pt | 1058.6 | 1186.3 | **+12.1%** |
| **长度 0.6/3000** | **800** | **0.6663** | **0.7063** | **+4.0pt** | 1073.4 | 1193.9 | **+11.2%** |
| **长度 1.0/5000，300 步，completion 1024** | **800** | **0.6663** | **0.7113** | **+4.5pt** | 1073.4 | 1288.7 | **+20.1%** |
| 长度 2.0/6000，500 步，completion 1280 | 800 | 0.6663 | 0.6675 | +0.1pt | 1073.4 | 1440.0 | **+34.2%** |

- 长度 0.6（800）：配对 both=467，base 独有=66，GRPO 独有=98，净 **+32**，McNemar **p=0.0152（显著）**；长度中位 +93 字符，528/800 题变长，**1.11×**。
- 长度 1.0 + 300 步（800）：配对 both=466，base 独有=67，GRPO 独有=103，净 **+36**，McNemar **p=0.0071（显著）**；长度中位 **+182 字符**，606/800 题变长，**1.20×**（目标 1.5×，仍未达标）。
- 长度 2.0 + 500 步（800）：配对 both=451，base 独有=82，GRPO 独有=83，净 **+1**，McNemar **p=1.0（不显著）**；长度中位 **+319 字符**，701/800 题变长，**1.34×**（仍不到 1.5×）。
- format_rate：0.78 → 0.95（len1.0）/ 0.92（len2.0）。
- **最佳平衡**是 len1.0 + 300 步（+4.5pt、1.20×）；**最长**是 len2.0 + 500 步（1.34×，但准确率持平）。

#### 4.4.1 长度-准确率权衡（Qwen2.5-1.5B-Instruct）

| 配置 | 步数 | 训练长度（首10%→尾10%，token） | 评测 Δacc | 评测 Δchars | 长度比值 |
|---|---|---|---|---|---|
| 长度 0.2/3000 | 150 | 574.9 → 498.8（−13%） | +0.0pt（n=300） | +9.9% | 1.10× |
| 长度 0.6/3000 | 150 | 582.0 → 513.2（−12%） | +4.0pt（p=0.015） | +11.2% | 1.11× |
| 长度 1.0/5000 | 300 | 575.2 → 605.1（+5%） | **+4.5pt（p=0.007）** | +20.1% | 1.20× |
| 长度 2.0/6000 | 500 | 599.5 → 691.3（+15%） | +0.1pt（p=1.0） | **+34.2%** | **1.34×** |

关键观察：

1. **只有 长度≥1.0 且步数≥300 时，训练长度才真正上升**（+5% → +15%）；前两组 150 步的训练长度是下降的。
2. **评测长度随奖励/步数单调上升**（1.10× → 1.11× → 1.20× → 1.34×），但**准确率先升后降**：峰值在 len1.0/300 步（+4.5pt），到 len2.0/500 步回落到 +0.1pt。
3. 这是典型的**长度-准确率权衡**：继续加大长度奖励，模型学会了写更长，但没有写得更对。len2.0/500 属于 plan 定义的第二类结局——"学会了更长，但未提升正确性"。
4. **1.34× 仍低于 1.5× 目标**，且代价是准确率增益归零。以当前奖励设计，同时满足"1.5× + 准确率提升"的配置尚未出现。

---

## 5. 分析：为什么长度没有增长

1. **正确性奖励主导。** correctness = 1.0，长但错的答案即使拿满长度分也不如短而对的答案；模型最优策略是"短而准"。
2. **基座初始输出已经很长。** Qwen2.5-Math-1.5B 基座在 MATH 上初始约 1000+ 字符（约 450 token），没有"从短变长"的空间；去掉 CoT 诱导后仍有约 1040 字符。
3. **长度奖励饱和/权重不足。** 0.2/3000 在 ~1800 字符处梯度很小；0.6/2000 在 ~500 token 就饱和；1.0/4000、2.5/5000 虽线性，但仍未改变贪心解码长度。
4. **768/1024 上限与截断。** 训练中 clipped_ratio 12–32%，模型偶尔写长但会撞上限，均值无法稳定抬升。
5. **loss 不是瓶颈。** TRL 默认 `loss_type=dapo` 已消除长度归一化偏置，`grpo` 的"偏向短答案"问题在此不适用。
6. **模型/数据选择比奖励权重更关键。** 换用通用 instruct 模型（Qwen2.5-1.5B-Instruct）后，长度从"平"变成稳定 **+11~12%**，且准确率显著 +4pt；继续加大权重（1.0/2.5）收益递减。这说明长度是否增长更大程度取决于初始模型与 prompt 行为，而非单纯加大长度奖励。

---

## 6. 结论

- **可复现（准确率）：** 规则奖励下的 GRPO 能显著提升 MATH 准确率——Qwen2.5-Math-1.5B 全参 +7.0pt（p<1e-4）；Qwen2.5-1.5B-Instruct 全参 +4.0pt（p=0.015）。
- **部分复现（长度）：** 通用 instruct 模型上，长度从 +9.9% 单调提升到 **+34.2%（1.34×）**（长度 2.0/6000、500 步、completion 1280，701/800 题变长，中位 +319 字符）；但仍未达到 1.5× 目标。
- **长度-准确率权衡：** 准确率峰值出现在长度 1.0/300 步（+4.5pt、1.20×，p=0.007）；继续加大到 2.0/500 步，长度升到 1.34× 但准确率回落到 +0.1pt（p=1.0）。说明当前奖励下"更长"与"更准"不可兼得。
- **未完全复现：** 没有任何配置同时达到 1.5× 长度与显著准确率提升；R1 的核心机制只被部分复现。
- **最佳综合配置：** Qwen2.5-1.5B-Instruct 全参 + GRPO 300 步 + 长度奖励 1.0/5000 + completion 1024（+4.5pt 准确率、+20.1% 长度，均显著）。

---

## 7. 复现命令

```bash
conda activate rl-algo
cd /work/2026/guotianhang/RL_final_work

# 数据（基座模型用纯文本 prompt）
python scripts/prepare_math_data.py --dataset math --no-chat --out data/math-base
# 短提示版本（可选）
python scripts/prepare_math_data.py --dataset math --no-chat --no-cot --out data/math-base-short

# 基线评测
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math-base/test.jsonl --model ./models/qwen2.5-math-1.5b \
  --limit 800 --out results/math15base-base800

# 1.5B 全参 GRPO（最佳配置：长度奖励 0.2/3000）
CUDA_VISIBLE_DEVICES=0 python -m rl_algo.train.grpo_single_turn \
  --task math --data data/math-base/train.jsonl \
  --model ./models/qwen2.5-math-1.5b --output outputs/r1-15b-len-grpo \
  --full-ft --group-size 8 --max-steps 150 --lr 5e-6 \
  --max-prompt-length 512 --max-completion-length 768 \
  --save-steps 50 > logs/r1-15b-len-grpo.log 2>&1 &

# 训练后评测
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math-base/test.jsonl --model outputs/r1-15b-len-grpo \
  --limit 800 --out results/math15-len-grpo800

# 一键 800 题对比报告
nohup setsid bash scripts/run_final_eval.sh > logs/final-eval-pipeline.log 2>&1 &
```

### 最佳综合配置：Qwen2.5-1.5B-Instruct 全参 + 长度奖励 0.6

```bash
# 模型与数据（chat prompt）
python -c "from huggingface_hub import snapshot_download as d; \
print(d('Qwen/Qwen2.5-1.5B-Instruct', local_dir='models/qwen2.5-1.5b-instruct'))"
python scripts/prepare_math_data.py --dataset math --out data/math

# 训练（150 步，长度奖励代码中设置为 0.6/3000 时对应本结果）
CUDA_VISIBLE_DEVICES=0 python -m rl_algo.train.grpo_single_turn \
  --task math --data data/math/train.jsonl \
  --model ./models/qwen2.5-1.5b-instruct --output outputs/qwen15i-len0.6-grpo \
  --full-ft --group-size 8 --max-steps 150 --lr 5e-6 \
  --max-prompt-length 512 --max-completion-length 768 \
  --save-steps 50 > logs/qwen15i-len0.6-grpo.log 2>&1 &

# 800 题评测 + 自动报告
nohup setsid bash scripts/run_qwen15i_800.sh > logs/qwen15i-800-pipeline.log 2>&1 &
```

---

## 8. 产物与局限

### 产物（本地，`results/` 与 `outputs/` 被 .gitignore 忽略）
- `results/math15-final/report.md`：800 题最终对比
- `results/math15-final/all-experiments.md`：全部实验汇总
- `results/math15-final/curves/*.csv`：各配置训练曲线
- `results/math15-final-snapshot-20261205-v2.tar.gz`：结果快照（含逐题样本、日志、代码 diff）
- `outputs/r1-15b-len-grpo`：Qwen2.5-Math 基座全参模型（含 ckpt-50/100/150）
- `results/qwen15i-final-len0.6-800/report.md`：Qwen2.5-1.5B-Instruct 最佳综合配置 800 题报告
- `results/qwen15i-base800/`、`results/qwen15i-len0.6-grpo800/`：800 题逐题结果
- `outputs/qwen15i-len0.6-grpo`：最佳综合配置全参模型

### 局限
- 单 seed；不同配置的评测题数不同（100/300/800），显著性以 800 题为准。
- 评测使用贪心解码（temperature=0），与训练采样长度分布不同。
- 未做过程/步骤奖励、多 seed、更长训练（500–1000 步）与更大 group 的系统实验。

### 后续若要继续
- 过程/步骤奖励（奖励中间推理步骤，而非总长度）；
- 初始输出真正更短的弱模型，制造长度增长空间；
- 500–1000 步长训练与 2–3 个 seed。
