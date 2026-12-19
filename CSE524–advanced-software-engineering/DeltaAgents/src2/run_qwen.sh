#!/usr/bin/env bash
# Run only local Qwen and model-free controls. Use a new directory for timed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export DELTA_RUN_DIR="${DELTA_RUN_DIR:-$PWD/.local/qwen-method}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="${PY:-python3}"
model="${QWEN_MODEL:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}"
mkdir -p "$DELTA_RUN_DIR"
if [[ -e "$DELTA_RUN_DIR/agents" || -e "$DELTA_RUN_DIR/comparators" ]]; then
    echo "Set DELTA_RUN_DIR to a fresh directory." >&2
    exit 1
fi
"$py" src2/baselines.py parent overlap retrieval
pids=()
stop_servers() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop_servers EXIT
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$model" --served-model-name qwen \
        --host 127.0.0.1 --port "$((19340+gpu))" --max-model-len 32768 \
        --gpu-memory-utilization 0.60 --attention-backend FLASH_ATTN --enforce-eager \
        > "$DELTA_RUN_DIR/server$gpu.log" 2>&1 &
    pids+=("$!")
done
for gpu in 0 1 2 3; do
    until curl -fsS "http://127.0.0.1:$((19340+gpu))/health" >/dev/null 2>&1; do
        kill -0 "${pids[gpu]}"
        sleep 2
    done
done
"$py" src2/qwen_agents.py
"$py" src2/qwen_group.py
"$py" src2/qwen_verify.py
