#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct 全参：长度奖励 1.0/5000，300 步，completion 1024。
# 训练完自动评测 800 题(base 已有 results/qwen15i-base800)并出报告。
# 启动：nohup setsid bash scripts/auto_qwen15i_len1_300.sh > logs/qwen15i-len1-300-pipeline.log 2>&1 &
set -u
cd /work/2026/guotianhang/RL_final_work

source /work/2026/guotianhang/miniconda3/etc/profile.d/conda.sh
conda activate rl-algo
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/work/2026/guotianhang/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MATH_LENGTH_WEIGHT=1.0
export MATH_LENGTH_CAP=5000

OUTDIR=results/qwen15i-final-len1.0-300
mkdir -p "$OUTDIR" logs
echo "RUNNING" > results/qwen15i-len1.0-300-STATUS
echo "[$(date '+%F %T')] start len1.0 300-step pipeline"

MIN_FREE=${MIN_FREE:-40000}
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F, -v m="$MIN_FREE" '{free=$3-$2; if (free>=m) print $1, free}' \
  | sort -k2 -nr | head -1 | awk '{print $1}')
G=${GPUS[0]:-0}
echo "[$(date '+%F %T')] using GPU $G"

CUDA_VISIBLE_DEVICES=$G python -m rl_algo.train.grpo_single_turn \
  --task math --data data/math/train.jsonl \
  --model ./models/qwen2.5-1.5b-instruct \
  --output outputs/qwen15i-len1.0-300 --full-ft \
  --group-size 8 --max-steps 300 --lr 5e-6 \
  --max-prompt-length 512 --max-completion-length 1024 --save-steps 50 \
  > logs/qwen15i-len1.0-300.log 2>&1
TRAIN_RC=$?
echo "[$(date '+%F %T')] train exit=$TRAIN_RC"
if [ "$TRAIN_RC" -ne 0 ]; then
  echo "TRAIN_FAILED" > results/qwen15i-len1.0-300-STATUS
  exit 1
fi

# 评测：训练后 800 题（base800 已存在）
CUDA_VISIBLE_DEVICES=$G python scripts/eval_math.py \
  --data data/math/test.jsonl --model outputs/qwen15i-len1.0-300 \
  --limit 800 --out results/qwen15i-len1.0-grpo800 \
  > logs/eval-qwen15i-len1.0-grpo800.log 2>&1
EVAL_RC=$?
echo "[$(date '+%F %T')] eval exit=$EVAL_RC"

python scripts/compare_reports.py \
  --base results/qwen15i-base800 --grpo results/qwen15i-len1.0-grpo800 \
  --out "$OUTDIR" --title "Qwen2.5-1.5B-Instruct full-FT len1.0 300 steps (800)" \
  | tee -a logs/qwen15i-len1-300-pipeline.log

if [ -f "$OUTDIR/report.md" ]; then
  echo "DONE" > results/qwen15i-len1.0-300-STATUS
  echo "[$(date '+%F %T')] DONE -> $OUTDIR/report.md"
else
  echo "EVAL_FAILED" > results/qwen15i-len1.0-300-STATUS
fi
