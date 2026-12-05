#!/usr/bin/env bash
# 800 题最终评测流水线：base vs len0.2 GRPO，结束后自动生成报告。
# 用法（后台，可断 SSH）：
#   nohup setsid bash scripts/run_final_eval.sh > logs/final-eval-pipeline.log 2>&1 &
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

mkdir -p results/math15-final logs

echo "[$(date '+%F %T')] start; visible GPUs:"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | sort -t, -k2 -n | head -2 | cut -d, -f1 | tr -d ' ')
G0=${GPUS[0]:-0}
G1=${GPUS[1]:-$G0}
echo "[$(date '+%F %T')] using GPU $G0 (base) and GPU $G1 (grpo)"

CUDA_VISIBLE_DEVICES=$G0 python scripts/eval_math.py \
  --data data/math-base/test.jsonl --model ./models/qwen2.5-math-1.5b \
  --limit 800 --out results/math15base-base800 \
  > logs/eval-final-base800.log 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=$G1 python scripts/eval_math.py \
  --data data/math-base/test.jsonl --model outputs/r1-15b-len-grpo \
  --limit 800 --out results/math15-len-grpo800 \
  > logs/eval-final-len-grpo800.log 2>&1 &
P1=$!

wait $P0; R0=$?
echo "[$(date '+%F %T')] base eval exit=$R0"
wait $P1; R1=$?
echo "[$(date '+%F %T')] grpo eval exit=$R1"

python scripts/final_report.py
RC=$?
echo "[$(date '+%F %T')] report exit=$RC"
echo "[$(date '+%F %T')] DONE. See results/math15-final/report.md"
