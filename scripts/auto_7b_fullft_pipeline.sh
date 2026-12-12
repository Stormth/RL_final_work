#!/usr/bin/env bash
# 7B 全参 GRPO 全自动流水线（可断 SSH）：
#   等 8 卡空闲 -> 2 步冒烟 -> 150 步训练 -> 800 题评测(base/训练后) -> 生成报告
#
# 启动：
#   nohup setsid bash scripts/auto_7b_fullft_pipeline.sh > logs/auto-7b-pipeline.log 2>&1 &
# 状态文件：
#   results/r1-7b-fullft/STATUS    # RUNNING / SMOKE_FAILED / TRAIN_FAILED / EVAL_FAILED / DONE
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

N=${N:-8}
MIN_FREE=${MIN_FREE:-40000}
OUT=results/r1-7b-fullft
mkdir -p "$OUT" logs
echo "RUNNING" > "$OUT/STATUS"
echo "[$(date '+%F %T')] pipeline start (N=$N MIN_FREE=$MIN_FREE)" | tee -a logs/auto-7b-pipeline.log

pick_gpus() {
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
    | awk -F, -v m="$MIN_FREE" '{free=$3-$2; if (free>=m) print $1, free}' \
    | sort -k2 -nr | head -n "$N" | awk '{print $1}')
  [ "${#GPUS[@]}" -eq "$N" ]
}

echo "[$(date '+%F %T')] waiting for $N GPUs >= ${MIN_FREE}MiB free ..." | tee -a logs/auto-7b-pipeline.log
until pick_gpus; do sleep 300; done
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}")
echo "[$(date '+%F %T')] using GPUs: $CUDA_VISIBLE_DEVICES" | tee -a logs/auto-7b-pipeline.log

FSDP_ARGS=(--use_fsdp --fsdp_version 1 --fsdp_sharding_strategy FULL_SHARD
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP
  --fsdp_transformer_layer_cls_to_wrap LlamaDecoderLayer
  --fsdp_state_dict_type FULL_STATE_DICT
  --fsdp_use_orig_params true --fsdp_cpu_ram_efficient_loading true
  --fsdp_sync_module_states true --fsdp_activation_checkpointing true
  --mixed_precision bf16 --num_processes "$N")

run_train() { # $1=group $2=completion $3=steps $4=output $5=log
  accelerate launch "${FSDP_ARGS[@]}" -m rl_algo.train.grpo_single_turn \
    --task math --data data/math/train.jsonl \
    --model ./models/deepseekmath-7b-instruct \
    --output "$4" --full-ft --group-size "$1" --lr 5e-6 \
    --max-prompt-length 512 --max-completion-length "$2" \
    --save-steps 50 --max-steps "$3" > "$5" 2>&1
}

# ---- 尝试配置 A：group 8 / completion 768 ----
echo "[$(date '+%F %T')] smoke A: group=8 completion=768" | tee -a logs/auto-7b-pipeline.log
run_train 8 768 2 outputs/r1-7b-fullft-smokeA logs/r1-7b-fullft-smokeA.log
OK=$?
GROUP=8; COMP=768
if [ "$OK" -ne 0 ]; then
  echo "[$(date '+%F %T')] smoke A failed ($OK); fallback B: group=4 completion=512" | tee -a logs/auto-7b-pipeline.log
  run_train 4 512 2 outputs/r1-7b-fullft-smokeB logs/r1-7b-fullft-smokeB.log
  OK=$?
  GROUP=4; COMP=512
fi
if [ "$OK" -ne 0 ]; then
  echo "SMOKE_FAILED" > "$OUT/STATUS"
  echo "[$(date '+%F %T')] smoke failed; see logs/r1-7b-fullft-smoke*.log" | tee -a logs/auto-7b-pipeline.log
  exit 1
fi
echo "$GROUP $COMP" > "$OUT/config.txt"
echo "[$(date '+%F %T')] training: group=$GROUP completion=$COMP steps=150" | tee -a logs/auto-7b-pipeline.log

# ---- 正式训练 ----
run_train "$GROUP" "$COMP" 150 outputs/r1-7b-fullft-grpo logs/r1-7b-fullft-grpo.log
if [ $? -ne 0 ]; then
  echo "TRAIN_FAILED" > "$OUT/STATUS"
  echo "[$(date '+%F %T')] training failed; see logs/r1-7b-fullft-grpo.log" | tee -a logs/auto-7b-pipeline.log
  exit 1
fi
echo "[$(date '+%F %T')] training done" | tee -a logs/auto-7b-pipeline.log

# ---- 评测：base 与训练后，各 800 题，并行 ----
G0=${GPUS[0]}; G1=${GPUS[1]}
CUDA_VISIBLE_DEVICES=$G0 python scripts/eval_math.py \
  --data data/math/test.jsonl --model ./models/deepseekmath-7b-instruct \
  --limit 800 --out results/r1-7b-base800 > logs/eval-r1-7b-base800.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=$G1 python scripts/eval_math.py \
  --data data/math/test.jsonl --model outputs/r1-7b-fullft-grpo \
  --limit 800 --out results/r1-7b-grpo800 > logs/eval-r1-7b-grpo800.log 2>&1 &
P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
echo "[$(date '+%F %T')] eval exit base=$R0 grpo=$R1" | tee -a logs/auto-7b-pipeline.log

python scripts/compare_reports.py \
  --base results/r1-7b-base800 --grpo results/r1-7b-grpo800 \
  --out results/r1-7b-final --title "7B Full-FT GRPO (group=$GROUP, completion=$COMP)" \
  | tee -a logs/auto-7b-pipeline.log

if [ -f results/r1-7b-final/report.md ]; then
  echo "DONE" > "$OUT/STATUS"
  echo "[$(date '+%F %T')] ALL DONE. See results/r1-7b-final/report.md" | tee -a logs/auto-7b-pipeline.log
else
  echo "EVAL_FAILED" > "$OUT/STATUS"
fi
