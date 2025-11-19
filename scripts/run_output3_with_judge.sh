#!/usr/bin/env bash
set -euo pipefail
# Runner script to start generator and judge vLLM servers and run synthesize for output_3

WORKDIR="/home/yuhan/work/REER_DeepWriter-main/REER_DeepWriter-main"
LOGDIR="/home/yuhan/work/REER_DeepWriter-main/logs"
RESULT_DIR="/home/yuhan/work/REER_DeepWriter-main/wholetest/results"
CONFIG="/home/yuhan/work/REER_DeepWriter-main/wholetest/run_config_output3_with_judge.yaml"
GEN_MODEL="/mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/"
JUDGE_MODEL="/mnt/nvme/quan/LLM-Models/qwen3-8b-base/"
GEN_PORT=2233

# GPU selection: detect available GPUs and limit total usage to at most 6
NUM_GPUS=0
if command -v nvidia-smi >/dev/null 2>&1; then
  NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || true)
fi
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
  NUM_GPUS=1
fi

# Judge-specific memory tuning (avoid judge inheriting generator's KV cache settings)
JUDGE_GPU_MEM_UTIL=0.45

MAX_TOTAL_GPUS=6
USE_GPUS=$NUM_GPUS
if [ "$USE_GPUS" -gt "$MAX_TOTAL_GPUS" ]; then
  USE_GPUS=$MAX_TOTAL_GPUS
fi

echo "Detected GPUs: $NUM_GPUS. Will use up to $USE_GPUS GPUs (total, including judge)."

# We'll reserve 1 GPU for the judge if at least 2 GPUs are available; otherwise judge may run on CPU.
GPU_COUNT=$USE_GPUS
echo "Assigning up to $GPU_COUNT GPUs for this run (reserve 1 for judge if possible)"

mkdir -p "$LOGDIR" "$RESULT_DIR"

echo "Starting generator vLLM (model=$GEN_MODEL) with retry/backoff strategy..."

# function to stop current generator (best-effort)
stop_gen() {
  if [ -f "$LOGDIR/gen_${GEN_PORT}.pid" ]; then
    OLD_PID=$(cat "$LOGDIR/gen_${GEN_PORT}.pid" 2>/dev/null || true)
    if [ -n "$OLD_PID" ] && ps -p "$OLD_PID" >/dev/null 2>&1; then
      echo "Killing old generator pid $OLD_PID"
      kill -9 "$OLD_PID" 2>/dev/null || true
    fi
    rm -f "$LOGDIR/gen_${GEN_PORT}.pid" || true
  fi
  # also try to kill any process listening on the port
  if command -v ss >/dev/null 2>&1; then
    PORTPID=$(ss -lntp 2>/dev/null | awk '/:2233 /{for(i=1;i<=NF;i++) if($i ~ /pid=/) {split($i,a,","); gsub("pid=","",a[1]); print a[1]}}' || true)
    if [ -n "$PORTPID" ]; then
      kill -9 $PORTPID 2>/dev/null || true
    fi
  fi
}


# determine available GPU list (limit to USE_GPUS)
AVAILABLE_GPUS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  while read -r line; do
    idx=$(echo "$line" | awk -F',' '{print $1}' | tr -d ' ')
    AVAILABLE_GPUS+=("$idx")
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits || true)
fi
if [ ${#AVAILABLE_GPUS[@]} -eq 0 ]; then
  AVAILABLE_GPUS=(0)
fi

# trim to the maximum total GPUs we will use
if [ ${#AVAILABLE_GPUS[@]} -gt $USE_GPUS ]; then
  AVAILABLE_GPUS=("${AVAILABLE_GPUS[@]:0:$USE_GPUS}")
fi

# Reserve last GPU for judge if possible
JUDGE_CUDA=""
JUDGE_TP=0
GEN_AVAILABLE=()
if [ ${#AVAILABLE_GPUS[@]} -ge 2 ]; then
  # reserve last for judge
  last_idx=$(( ${#AVAILABLE_GPUS[@]} - 1 ))
  JUDGE_CUDA="${AVAILABLE_GPUS[$last_idx]}"
  JUDGE_TP=1
  # generator can use the earlier GPUs
  if [ $last_idx -gt 0 ]; then
    GEN_AVAILABLE=("${AVAILABLE_GPUS[@]:0:$last_idx}")
  else
    GEN_AVAILABLE=( )
  fi
else
  # not enough GPUs to reserve one for judge; generator will use whatever is available
  GEN_AVAILABLE=("${AVAILABLE_GPUS[@]}")
fi

# Single, fixed allocation: use first N-1 GPUs for generator and reserve last GPU for judge
# We will allocate up to 6 GPUs total (GEN: 0..4, JUDGE: 5) when available.
TOTAL_WANTED=6
if [ ${#AVAILABLE_GPUS[@]} -lt $TOTAL_WANTED ]; then
  echo "Warning: fewer than $TOTAL_WANTED GPUs available; using all available: ${AVAILABLE_GPUS[*]}"
fi

# Prepare GEN and JUDGE device lists deterministically.
# Use TP sizes that vLLM supports (e.g. 2,4,6,8). Avoid TP=5 which causes divisibility errors.
if [ ${#AVAILABLE_GPUS[@]} -ge 6 ]; then
  # Use 6 GPUs total: generator on first 4 GPUs (TP=4), judge on next 2 GPUs (TP=2).
  GEN_DEVICES=("${AVAILABLE_GPUS[@]:0:4}")
  JUDGE_DEVICES=("${AVAILABLE_GPUS[@]:4:2}")
  JUDGE_TP=2
elif [ ${#AVAILABLE_GPUS[@]} -ge 2 ]; then
  # Fallback: reserve last GPU for judge (single-GPU judge), generator uses the rest.
  last_idx=$(( ${#AVAILABLE_GPUS[@]} - 1 ))
  JUDGE_DEVICES=("${AVAILABLE_GPUS[$last_idx]}")
  GEN_DEVICES=("${AVAILABLE_GPUS[@]:0:$last_idx}")
  JUDGE_TP=1
else
  # Only one device -> generator uses it, judge will run on CPU
  GEN_DEVICES=("${AVAILABLE_GPUS[@]}")
  JUDGE_DEVICES=()
  JUDGE_TP=0
fi

GEN_TP=${#GEN_DEVICES[@]}
if [ $GEN_TP -eq 0 ]; then
  echo "No GPUs allocated for generator. Exiting." >&2
  exit 1
fi

CUDA_LIST=$(IFS=, ; echo "${GEN_DEVICES[*]}")
export CUDA_VISIBLE_DEVICES="$CUDA_LIST"

# conservative memory settings for multi-GPU (generator)
GPU_MEM_UTIL=0.20
KV_CACHE_BYTES=1200000000

echo "Starting generator on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES with -tp $GEN_TP"
stop_gen
nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 TORCH_COMPILE_DISABLE=1 PYTORCH_NVFUSER_DISABLE=1 \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$GEN_MODEL" --port $GEN_PORT --disable-log-requests --max-model-len 16000 -tp ${GEN_TP} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} --kv-cache-memory ${KV_CACHE_BYTES} --trust-remote-code \
  > "$LOGDIR/gen_${GEN_PORT}.log" 2>&1 &
echo $! > "$LOGDIR/gen_${GEN_PORT}.pid"

# wait up to 180s for generator health (single attempt)
echo "Waiting up to 180s for generator health (single attempt) ..."
COUNT=0
GEN_READY=0
while [ $COUNT -lt 36 ]; do
  status=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:2233/health || true)
  if [ "$status" = "200" ]; then
    echo "Generator healthy with -tp $GEN_TP"
    GEN_READY=1
    break
  fi
  echo "waiting for gen (tp=$GEN_TP)... ($COUNT) status=$status"
  sleep 5
  COUNT=$((COUNT+1))
done
if [ $GEN_READY -ne 1 ]; then
  echo "Generator failed to become healthy (single-attempt). See $LOGDIR/gen_${GEN_PORT}.log" >&2
  exit 1
fi

echo "Starting judge vLLM (model=$JUDGE_MODEL) ..."
# kill existing judge if pid file exists
if [ -f "$LOGDIR/judge_22233.pid" ]; then
  OLD_PID=$(cat "$LOGDIR/judge_22233.pid" 2>/dev/null || true)
  if [ -n "$OLD_PID" ]; then
    kill "$OLD_PID" 2>/dev/null || true
  fi
fi
if [ ${#JUDGE_DEVICES[@]} -gt 0 ]; then
  JUDGE_CUDA_LIST=$(IFS=, ; echo "${JUDGE_DEVICES[*]}")
  export CUDA_VISIBLE_DEVICES="$JUDGE_CUDA_LIST"
else
  unset CUDA_VISIBLE_DEVICES || true
fi
nohup env TORCH_COMPILE_DISABLE=1 PYTORCH_NVFUSER_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$JUDGE_MODEL" --port 22233 --disable-log-requests --max-model-len 12000 -tp ${JUDGE_TP} \
  --gpu-memory-utilization ${JUDGE_GPU_MEM_UTIL} --kv-cache-memory 3500000000 --trust-remote-code \
  > "$LOGDIR/judge_22233.log" 2>&1 &
echo $! > "$LOGDIR/judge_22233.pid"

echo "Waiting for judge to become healthy (http://127.0.0.1:22233/health) ..."
for i in {1..60}; do
  status=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:22233/health || true)
  if [ "$status" = "200" ]; then
    echo "Judge healthy"
    break
  fi
  echo "waiting... ($i) status=$status"
  sleep 5
done

echo "Running synthesize pipeline (output_3) ..."
cd "$WORKDIR"
env TORCH_COMPILE_DISABLE=1 \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m synthesize_deep_reasoning.synthesize \
  --config_file "$CONFIG" \
  --model "$GEN_MODEL" --posterior_model "$JUDGE_MODEL" \
  --port $GEN_PORT --rank 0 --total-ranks 1 --num-cpus 4 \
  |& tee "$LOGDIR/synthesize_output3_with_judge.log"

echo "Done. Outputs (prefix): $RESULT_DIR/output_3*"
echo "Logs: $LOGDIR/synthesize_output3_with_judge.log"
