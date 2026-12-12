#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct 长度奖励 0.6 版：base vs GRPO 各 800 题，并自动出报告。
# 启动：nohup setsid bash scripts/run_qwen15i_800.sh > logs/qwen15i-800-pipeline.log 2>&1 &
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

OUT=results/qwen15i-final-len0.6-800
mkdir -p "$OUT" logs
echo "RUNNING" > results/qwen15i-len0.6-800-STATUS
echo "[$(date '+%F %T')] start 800-question eval (base vs len0.6)"

MIN_FREE=${MIN_FREE:-12000}
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F, -v m="$MIN_FREE" '{free=$3-$2; if (free>=m) print $1, free}' \
  | sort -k2 -nr | head -2 | awk '{print $1}')
G0=${GPUS[0]:-0}; G1=${GPUS[1]:-$G0}
echo "[$(date '+%F %T')] GPUs: $G0 $G1"

CUDA_VISIBLE_DEVICES=$G0 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/qwen2.5-1.5b-instruct \
  --limit 800 --out results/qwen15i-base800 > logs/eval-qwen15i-base800.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=$G1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model outputs/qwen15i-len0.6-grpo \
  --limit 800 --out results/qwen15i-len0.6-grpo800 > logs/eval-qwen15i-len0.6-grpo800.log 2>&1 &
P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
echo "[$(date '+%F %T')] eval exit base=$R0 grpo=$R1"

python scripts/compare_reports.py \
  --base results/qwen15i-base800 --grpo results/qwen15i-len0.6-grpo800 \
  --out "$OUT" --title "Qwen2.5-1.5B-Instruct full-FT len0.6 (800)" \
  | tee -a logs/qwen15i-800-pipeline.log

if [ -f "$OUT/report.md" ]; then
  echo "DONE" > results/qwen15i-len0.6-800-STATUS
  echo "[$(date '+%F %T')] DONE -> $OUT/report.md"
else
  echo "EVAL_FAILED" > results/qwen15i-len0.6-800-STATUS
fi
