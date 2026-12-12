#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct 全参：长度奖励 2.0/6000，500 步，completion 1280。
# 若 1280 OOM 自动回退 1024。训练完自动评测 800 并出报告。
# 启动：nohup setsid bash scripts/auto_qwen15i_len2_500.sh > logs/qwen15i-len2-500-pipeline.log 2>&1 &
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
export MATH_LENGTH_WEIGHT=2.0
export MATH_LENGTH_CAP=6000

OUTDIR=results/qwen15i-final-len2.0-500
mkdir -p "$OUTDIR" logs
echo "RUNNING" > results/qwen15i-len2.0-500-STATUS
echo "[$(date '+%F %T')] start len2.0 500-step pipeline"

MIN_FREE=${MIN_FREE:-40000}
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F, -v m="$MIN_FREE" '{free=$3-$2; if (free>=m) print $1, free}' \
  | sort -k2 -nr | head -1 | awk '{print $1}')
G=${GPUS[0]:-0}
echo "[$(date '+%F %T')] using GPU $G"

run_train() { # $1=completion $2=steps $3=output $4=log
  CUDA_VISIBLE_DEVICES=$G python -m rl_algo.train.grpo_single_turn \
    --task math --data data/math/train.jsonl \
    --model ./models/qwen2.5-1.5b-instruct \
    --output "$3" --full-ft --group-size 8 --max-steps "$2" --lr 5e-6 \
    --max-prompt-length 512 --max-completion-length "$1" --save-steps 50 \
    > "$4" 2>&1
}

# 2 步冒烟：先试 1280
run_train 1280 2 outputs/qwen15i-len2.0-smokeA logs/qwen15i-len2.0-smokeA.log
SMOKE=$?
COMP=1280
if [ "$SMOKE" -ne 0 ]; then
  echo "[$(date '+%F %T')] smoke 1280 failed; fallback 1024" | tee -a logs/qwen15i-len2-500-pipeline.log
  run_train 1024 2 outputs/qwen15i-len2.0-smokeB logs/qwen15i-len2.0-smokeB.log
  SMOKE=$?
  COMP=1024
  if [ "$SMOKE" -ne 0 ]; then
    echo "SMOKE_FAILED" > results/qwen15i-len2.0-500-STATUS
    exit 1
  fi
fi
echo "[$(date '+%F %T')] training 500 steps completion=$COMP" | tee -a logs/qwen15i-len2-500-pipeline.log

run_train "$COMP" 500 outputs/qwen15i-len2.0-500 logs/qwen15i-len2.0-500.log
RC=$?
echo "[$(date '+%F %T')] train exit=$RC"
if [ "$RC" -ne 0 ]; then
  echo "TRAIN_FAILED" > results/qwen15i-len2.0-500-STATUS
  exit 1
fi

CUDA_VISIBLE_DEVICES=$G python scripts/eval_math.py \
  --data data/math/test.jsonl --model outputs/qwen15i-len2.0-500 \
  --limit 800 --out results/qwen15i-len2.0-grpo800 \
  > logs/eval-qwen15i-len2.0-grpo800.log 2>&1
echo "[$(date '+%F %T')] eval exit=$?"

python scripts/compare_reports.py \
  --base results/qwen15i-base800 --grpo results/qwen15i-len2.0-grpo800 \
  --out "$OUTDIR" --title "Qwen2.5-1.5B-Instruct full-FT len2.0 500 steps (800, completion=$COMP)" \
  | tee -a logs/qwen15i-len2-500-pipeline.log

if [ -f "$OUTDIR/report.md" ]; then
  echo "DONE" > results/qwen15i-len2.0-500-STATUS
  echo "[$(date '+%F %T')] DONE -> $OUTDIR/report.md"
else
  echo "EVAL_FAILED" > results/qwen15i-len2.0-500-STATUS
fi
