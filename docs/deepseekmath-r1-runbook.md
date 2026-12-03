# DeepSeekMath-7B 小规模复现 R1：执行手册

> 本文件面向在集群上执行训练的 agent。照着§1–§7 做即可，不需要读其他文档。
> 分支：`feat/deepseekmath-r1`　预计总耗时：**6–8 小时**（含下载与评测）

---

## 0. 目标与预期（先看这一段，避免期待错位）

**要复现的机制**（不是复现分数）：

1. 用 GRPO + 纯规则奖励（正确性 + 格式），在 GSM8K 上对 DeepSeekMath-7B 做 RL；
2. 观察 **回答长度是否随训练增长**——这是 R1 论文里"推理涌现"的第一信号；
3. 观察 **准确率是否提升**。

| 现象 | 判定 |
|---|---|
| 长度 200 → 500+，准确率 +3pt 以上 | ✅ 机制复现成功 |
| 长度涨、准确率不动 | ⚠️ 学会了啰嗦，不是推理（降 lr 或加长度惩罚） |
| 两者都不动 | ❌ RL 没生效，lr 提 3 倍再来 |

**不要承诺**：671B 级别的绝对分数、自我检查行为的必然出现。

---

## 1. 环境与代码

```bash
conda activate rl-algo
cd /work/2026/guotianhang/RL_final_work
git fetch origin && git checkout feat/deepseekmath-r1

export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/work/2026/guotianhang/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export HF_HUB_DISABLE_XET=1

python -c "from rl_algo.math_task import is_correct; print(is_correct('#### 42','42'))"
# 期望输出 True
```

若 `datasets` 缺失：`pip install -e ".[train]"`。

---

## 2. 下载模型（约 15GB，20–40 分钟）

**首选 instruct 版**（格式稳定，奖励能正常计算）：

```bash
python -c "from huggingface_hub import snapshot_download as d; \
print(d('deepseek-ai/deepseek-math-7b-instruct', local_dir='models/deepseekmath-7b-instruct'))"
```

验证：

```bash
test -f models/deepseekmath-7b-instruct/config.json && echo OK
du -sh models/deepseekmath-7b-instruct     # 约 15G
```

> 备选：`deepseek-ai/deepseek-math-7b-base`（更接近 R1-Zero 的"纯 base"设定，但它没有 chat template，
> 且不保证按 `####` 输出格式。若用 base，先按 §4 跑冒烟，格式失败率超过 50% 就换回 instruct。）

---

## 3. 准备数据（约 2 分钟）

```bash
python scripts/prepare_math_data.py --dataset gsm8k --out data/math
```

- 若用 **base** 模型，加 `--no-chat`（生成纯文本 prompt）；
- 输出：`data/math/train.jsonl`（7.5k）、`data/math/test.jsonl`（1.3k）；
- 字段：`task_id / question / gold / prompt`。

验证：

```bash
head -c 400 data/math/test.jsonl
```

---

## 4. 基线评测（先判断有没有提升空间，约 20 分钟）

```bash
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --limit 100 --out results/math-base100
```

**判据**：

| base 准确率 | 含义 | 动作 |
|---|---|---|
| < 70% | 有提升空间 | ✅ 继续 |
| 70–85% | 空间偏小 | 可继续，但要接受提升幅度小 |
| > 85% | 天花板效应 | 改用 `--dataset math`（更难）重做 §3 |

同时看 `avg_chars`（平均输出字符数）——这是长度的基线值。

---

## 5. 冒烟训练（30 步，约 20 分钟）

```bash
CUDA_VISIBLE_DEVICES=2 nohup python -m rl_algo.train.grpo_single_turn \
  --task math \
  --data data/math/train.jsonl \
  --model ./models/deepseekmath-7b-instruct \
  --output outputs/r1-smoke \
  --group-size 8 --max-steps 30 \
  --lr 5e-6 --max-prompt-length 512 --max-completion-length 768 \
  --save-steps 30 > logs/r1-smoke.log 2>&1 &
```

3 分钟后检查：

```bash
grep -o "'reward': '[^']*'" logs/r1-smoke.log | tail -5
grep -o "'completions/mean_length': '[^']*'" logs/r1-smoke.log | tail -5
```

| 现象 | 含义 | 处理 |
|---|---|---|
| `reward` 在 0.3–0.8 之间波动 | ✅ 正常 | 继续 §6 |
| `reward` 恒为 0 | 答案抽不出来 | 检查 `avg_chars`；若输出不含 `####`，换 instrct 模型或改提示 |
| `mean_length` 一开始就 1000+ | 模型已在写长推理 | 正常，关注它是否继续增长 |
| OOM | 显存不够 | `--group-size 4 --max-completion-length 512` |

---

## 6. 正式训练（150 步，约 5–6 小时）

```bash
CUDA_VISIBLE_DEVICES=2 nohup python -m rl_algo.train.grpo_single_turn \
  --task math \
  --data data/math/train.jsonl \
  --model ./models/deepseekmath-7b-instruct \
  --output outputs/r1-grpo \
  --group-size 8 --max-steps 150 \
  --lr 5e-6 --max-prompt-length 512 --max-completion-length 768 \
  --save-steps 50 > logs/r1-grpo.log 2>&1 &
echo "PID $!"
```

**超参说明**（改之前先看）：

| 参数 | 值 | 理由 |
|---|---|---|
| `--lr` | **5e-6** | 7B LoRA 的 GRPO 常用量级；1e-5 容易训崩 |
| `--group-size` | 8 | 数学题答案多样，8 条才有组内差异 |
| `--max-completion-length` | 768 | 给推理留空间；R1 训练中长度会自然增长 |
| `--max-steps` | 150 | 约 5–6 小时；50 步存一次 ckpt 便于早停 |

每 50 步的 ckpt 在 `outputs/r1-grpo/checkpoint-{50,100,150}`，**可以分别评测**。

---

## 7. 评测与对比（约 30 分钟 / 个）

```bash
# 最终模型
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --adapter outputs/r1-grpo --limit 200 --out results/math-grpo

# 中途 ckpt（可选）
CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --adapter outputs/r1-grpo/checkpoint-50 --limit 200 --out results/math-ckpt50
```

汇总对比：

```bash
python -c "
import json
for name in ('math-base100','math-grpo','math-ckpt50'):
    try:
        d=json.load(open(f'results/{name}/summary.json'))
        print(f'{name:16s} acc={d[\"accuracy\"]:.3f} avg_chars={d[\"avg_chars\"]:.0f} format={d[\"format_rate\"]:.2f}')
    except FileNotFoundError:
        print(f'{name:16s} 缺失')
"
```

**核心结论看两个数**：`accuracy` 和 `avg_chars`（长度）。两者同时上升才是"推理被激发"。

---

## 8. 时间表

| 步骤 | 耗时 | 可并行 |
|---|---|---|
| §1 环境 | 2 min | — |
| §2 下载模型 | 20–40 min | 与 §3 并行 |
| §3 数据 | 2 min | — |
| §4 基线 100 题 | 20 min | — |
| §5 冒烟 30 步 | 20 min | — |
| §6 正式 150 步 | 5–6 h | 可同时跑第二个配置 |
| §7 评测 | 30 min | — |

---

## 9. 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `CUDA out of memory` | 7B + GRPO 约 38GB，卡被占 | 换空卡；或 `--group-size 4 --max-completion-length 512` |
| `reward` 恒 0 | 答案抽取失败 / 模型不按 `####` 输出 | 看 `logs` 里的 `avg_chars`；换 instruct；或临时把格式奖励权重调高 |
| `mean_length` 不涨 | lr 太小 | `--lr 1e-5` 重跑，观察前 30 步 |
| `mean_length` 暴涨但 acc 不涨 | 学到了啰嗦 | `--lr 2e-6`，或加长度惩罚（需改 `math_task.math_rewards`） |
| `datasets` 下载失败 | 网络 | 确认 `HF_ENDPOINT` 已设为 hf-mirror |
| 训练中途崩 | 抢占 / OOM | 用 `--save-steps 50` 的 ckpt 续跑或直接评测 |

---

## 10. 交付物

1. `logs/r1-grpo.log`（完整训练日志，含每步 reward 与长度）
2. `outputs/r1-grpo/`（LoRA adapter + ckpt）
3. `results/math-base100/summary.json`、`results/math-grpo/summary.json`
4. 一句话结论：**长度是否增长、准确率是否提升、各多少**

把第 4 条和两个 `summary.json` 贴回群里即可。
