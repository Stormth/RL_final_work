# 数学推理 RL 主线：四天执行计划

> 分支：`feat/deepseekmath-r1`
> 生效日期：2026-12-03　交付：2026-12-08　汇报：约 2026-12-15
> 本文件是**唯一执行依据**。执行 agent 请从头读完再动手，不要跳步、不要改超参。

---

## 0. 决策记录

| 项 | 旧方案（代码题） | 新方案（数学题） |
|---|---|---|
| 任务 | LeetCode 函数题，隐藏测试判分 | GSM8K / MATH，答案比对 |
| 观测量 | pass@1 | **准确率 + 推理长度** |
| 结论 | 负结果（5 组实验，见附录 A） | 复现 R1 的机制：长度增长 + 准确率提升 |

**换题理由**（写进报告引言）：

1. 代码题的奖励依赖沙箱判题，噪声大（格式/超时/异常），且 1.5B 与 7B 的 pass@1 只有 8.6% / 33%，RL 的信号太稀疏；
2. 数学题的奖励是字符串比对，**零歧义、零延迟**；
3. R1 论文的核心可观测现象是"**推理长度随 RL 增长**"，这个指标只有在数学/推理任务上才清晰。

---

## 1. 验收标准

**必须拿到三个数字**：

| 指标 | 基线 | 目标 |
|---|---|---|
| 测试集准确率 | base 模型 | **≥ base + 3pt** |
| 平均输出长度 | base 模型 | **≥ 1.5×** |
| 训练 reward | 初始 | 全程上升趋势 |

**报告结论允许的三种形态**：

- 长度涨 + 准确率涨 → "机制复现成功"（最好）
- 长度涨 + 准确率不动 → "学会了更长，但未提升正确性"（可写，需分析）
- 两者都不动 → "小规模 RL 不足以激发推理"（可写，需附 KL 与步数）

失败不是灾难，**没有数据才是**。

---

## 2. 四天排期

| 时间 | 任务 | 预计 | Gate |
|---|---|---|---|
| **D1 晚（12/3）** | 下载模型 → 准备 GSM8K → 基线 100 题 | 1h | **G1：base 准确率 < 85%** |
| **D1 晚** | 冒烟 30 步 | 20 min | **G2：reward 非零且波动、长度可读** |
| **D1 夜** | 正式训练 150 步（后台过夜） | 5–6h | **G3：长度呈上升趋势** |
| **D2 上午（12/4）** | 评测最终模型 + 3 个 ckpt | 1.5h | **G4：准确率 ≥ base + 3pt** |
| **D2 下午** | 第二组配置（lr 1e-5）或第二 seed | 5h | — |
| **D3（12/5–12/6）** | 报告改写（数学主线 + 代码附录） | 2 天 | — |
| **D4（12/7）** | 图表、答辩稿、缓冲 | 1 天 | — |
| **12/8** | 交付 | — | — |

**G1 不过（base > 85%）**：立刻改用 `--dataset math`，重做数据与基线。**这是唯一允许改变数据集的情况。**

---

## 3. 执行步骤（对应 runbook）

完整命令见 `docs/deepseekmath-r1-runbook.md`，这里只列顺序与门槛：

```bash
# 0. 代码（目录不存在则克隆）
REPO_URL=https://github.com/Stormth/RL_final_work.git
DIR=/work/2026/guotianhang/RL_final_work
[ -d "$DIR/.git" ] || git clone "$REPO_URL" "$DIR"
cd "$DIR"
git remote set-url origin "$REPO_URL"
git fetch origin feat/deepseekmath-r1
git checkout -B feat/deepseekmath-r1 origin/feat/deepseekmath-r1

# 1. 环境
conda activate rl-algo
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/work/2026/guotianhang/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export HF_HUB_DISABLE_XET=1

# 2. 模型（15GB，20–40 分钟）
python -c "from huggingface_hub import snapshot_download as d; \
print(d('deepseek-ai/deepseek-math-7b-instruct', local_dir='models/deepseekmath-7b-instruct'))"

# 3. 数据（2 分钟）
python scripts/prepare_math_data.py --dataset gsm8k --out data/math

# 4. 【G1】基线 100 题（20 分钟）
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --limit 100 --out results/math-base100

# 5. 【G2】冒烟 30 步（20 分钟）
CUDA_VISIBLE_DEVICES=2 python -m rl_algo.train.grpo_single_turn \
  --task math --data data/math/train.jsonl \
  --model ./models/deepseekmath-7b-instruct --output outputs/r1-smoke \
  --group-size 8 --max-steps 30 --lr 5e-6 \
  --max-prompt-length 512 --max-completion-length 768

# 6. 【G3】正式训练 150 步（过夜）
CUDA_VISIBLE_DEVICES=2 nohup python -m rl_algo.train.grpo_single_turn \
  --task math --data data/math/train.jsonl \
  --model ./models/deepseekmath-7b-instruct --output outputs/r1-grpo \
  --group-size 8 --max-steps 150 --lr 5e-6 \
  --max-prompt-length 512 --max-completion-length 768 \
  --save-steps 50 > logs/r1-grpo.log 2>&1 &

# 7. 【G4】评测（30 分钟）
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --adapter outputs/r1-grpo --limit 200 --out results/math-grpo
```

---

## 4. 超参（**不许改**）

| 参数 | 值 | 理由 |
|---|---|---|
| `--task` | `math` | 切换奖励函数 |
| `--group-size` | 8 | 数学答案多样，8 条才有组内差异 |
| `--lr` | **5e-6** | 7B LoRA 的 GRPO 常用量级；1e-5 容易训崩 |
| `--max-steps` | 150 | 约 5–6 小时，单卡一夜 |
| `--max-prompt-length` | 512 | GSM8K 题面短 |
| `--max-completion-length` | 768 | 给推理留空间，训练中会自然增长 |
| `--save-steps` | 50 | 便于早停与曲线对比 |

**唯一允许的例外**：OOM 时按 §7 调整 `group-size` 与 `max-completion-length`，并在汇报中说明。

---

## 5. 判据细则

### G1 基线（必须停在这里汇报）

```bash
cat results/math-base100/summary.json
```

| `accuracy` | 动作 |
|---|---|
| < 70% | 直接进 G2 |
| 70–85% | 进 G2，但预期提升幅度小，报告里注明 |
| > 85% | **停下汇报**，改用 MATH 数据集重做 §3 的第 3、4 步 |

同时记下 `avg_chars`（长度基线）。

### G2 冒烟（3 分钟后检查）

```bash
grep -o "'reward': '[^']*'" logs/r1-smoke.log | tail -5
grep -o "'completions/mean_length': '[^']*'" logs/r1-smoke.log | tail -5
```

| 现象 | 动作 |
|---|---|
| reward 在 0.2–0.9 波动 | ✅ 进 G3 |
| reward 恒为 0 | 答案抽取失败 → 检查 `avg_chars`；确认模型输出含 `####`；否则换 base→instruct 或换数据集 |
| OOM | 按 §7 降配置 |

### G3 训练中（每 30 分钟看一次）

```bash
grep -o "'completions/mean_length': '[^']*'" logs/r1-grpo.log | tail -5
grep -o "'reward': '[^']*'" logs/r1-grpo.log | tail -5
```

| 现象 | 结论 |
|---|---|
| 长度上升 + reward 上升 | ✅ 最好情况 |
| 长度上升 + reward 平 | ⚠️ 啰嗦化，记录并在报告中分析 |
| 长度平 + reward 平 | ❌ lr 太小，停下汇报（不自行改参） |

### G4 评测

对比 `results/math-base100/summary.json` 与 `results/math-grpo/summary.json` 的 `accuracy` 与 `avg_chars`。

---

## 6. 产物清单（必须保留）

| 路径 | 内容 |
|---|---|
| `logs/r1-grpo.log` | 完整训练日志（reward、长度、KL 每步） |
| `outputs/r1-grpo/` | LoRA adapter + checkpoint-{50,100,150} |
| `results/math-base100/summary.json` | 基线 |
| `results/math-grpo/summary.json` | 训练后 |
| `results/math-ckpt{50,100}/summary.json` | 曲线点（可选但推荐） |

汇报格式（**必须按这个格式贴**）：

```
G1 基线: accuracy=0.xxx avg_chars=xxx
G2 冒烟: reward=[0.4,0.5,0.6] mean_length=[210,240,260]
G3 训练: 150 步完成，长度 210→480，reward 0.45→0.62
G4 评测: accuracy 0.xxx→0.xxx，avg_chars 210→xxx
产物: outputs/r1-grpo, logs/r1-grpo.log
异常: 无 / 具体描述
```

---

## 7. 排错（按表处理，不要自创方案）

| 现象 | 处理 |
|---|---|
| CUDA OOM | `--group-size 4 --max-completion-length 512`，重跑当前步骤 |
| reward 恒 0 | 检查输出是否含 `####`；若模型不遵守格式，把 `math_task.math_rewards` 的格式奖励从 0.2 提到 0.5 后重试 |
| 长度不涨 | 不要自己调 lr，**停下汇报** |
| 下载失败 | 确认 `HF_ENDPOINT`；`HF_HUB_DISABLE_XET=1`；`max_workers=1` 重试 |
| 节点被抢占 | 用 `--save-steps 50` 的 ckpt 续跑或直接评测 |

---

## 8. 报告结构（写作者用）

| 章节 | 内容 | 数据来源 |
|---|---|---|
| 摘要 | 换题动机 + 三个数字 | §1 |
| 1 引言 | 为什么从代码改到数学 | §0 |
| 2 方法 | GRPO 目标、规则奖励（正确性 1.0 + 格式 0.2）、长度作为涌现指标 | 本文件 |
| 3 实验设置 | GSM8K/MATH、DeepSeekMath-7B、150 步、配对 bootstrap（如做多 seed） | §4 |
| 4 结果 | 长度曲线 + 准确率，ckpt-50/100/150 | G3/G4 |
| 5 讨论 | 长度与准确率是否同向；与 R1 的对照 | G3/G4 |
| 附录 A | **代码任务负结果**（5 组实验、KL 0.0008、7 题行为变化） | 仓库 README |
| 附录 B | 复现命令 | runbook |

附录 A 保留原项目的全部数据，用来证明"换题不是逃避，是排除后的选择"。

---

## 9. 执行 agent 行为规范

1. **先读完本文件与 `docs/deepseekmath-r1-runbook.md` 再执行**；
2. **按 §3 顺序执行，每个 Gate 停下汇报**，不要一口气跑到底；
3. **不改 §4 的超参**；OOM 按 §7 调整并说明；
4. 所有命令用 `nohup ... > logs/xxx.log 2>&1 &`，便于事后取日志；
5. 产物路径按 §6，不要改名；
6. 遇到表外错误，先贴日志，不要自行重装环境或换模型。
