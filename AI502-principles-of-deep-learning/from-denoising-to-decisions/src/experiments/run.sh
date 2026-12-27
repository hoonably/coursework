#!/usr/bin/env bash
set -euo pipefail

runs="$(cd -- "$(dirname -- "$0")" && pwd)"
host="${1:?Specify the juyu or uai shard}"
case "$host" in juyu|uai) ;; *) exit 2 ;; esac
study="${2:?Specify the experiment; see reproducing.md}"
shift 2

: "${COSMOS_POLICY_ROOT:?Set the pinned Cosmos Policy checkout path}"
: "${PAPER_REMOTE_HOST:?Set the SSH address for the uai shard}"
: "${PAPER_REMOTE_RUNS:?Set the absolute staged workspace path on the uai shard}"
python="${PAPER_PYTHON:-$COSMOS_POLICY_ROOT/.venv/bin/python}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export COSMOS_POLICY_ROOT PAPER_REMOTE_HOST PAPER_REMOTE_RUNS
export PAPER_SEARCH_SLOTS="${PAPER_SEARCH_SLOTS:-3}"
unset PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID DETERMINISTIC=True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS=2
export PYTHONPATH="$runs/common:$runs/aloha-inputs:$COSMOS_POLICY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${PAPER_EXTRA_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$PAPER_EXTRA_PYTHONPATH:$PYTHONPATH"
fi

need_aloha() {
    : "${PAPER_ROBOT_XML:?Set the path to the pinned ALOHA Menagerie XML}"
    export PAPER_ROBOT_XML
    if [[ "$host" == uai ]]; then export ALOHA_UAI_OFFLINE_REGISTRATION=1; fi
}

need_gpu_group() {
    : "${PAPER_GPU_IDS:?Set four physical GPU indices (comma-separated)}"
    if ! [[ "$PAPER_GPU_IDS" =~ ^[0-9]+(,[0-9]+){3}$ ]]; then
        printf '%s\n' 'PAPER_GPU_IDS requires four numeric indices.' >&2
        exit 2
    fi
    export PAPER_GPU_IDS
}

need_robocasa() {
    rc="$HF_HUB_CACHE/models--nvidia--Cosmos-Policy-RoboCasa-Predict2-2B/snapshots/4b2a04c80d97202f86127ebec80461e8016ec1dc"
    export RC_PINNED_EVAL_CHECKPOINT="$rc/Cosmos-Policy-RoboCasa-Predict2-2B.pt"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled
    local gpu_default="${PAPER_GPU_IDS:-0}"
    export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${gpu_default%%,*}}"
    cd "$COSMOS_POLICY_ROOT"
    printf '%s\n' \
        'a95c74f33f519f4c0ce048c3ba2694989d3a7c431bf0f324a274413cde4c0b47  cosmos_policy/experiments/robot/cosmos_utils.py' \
        '32aa3b78ff33c9d159a91bba880953f467740f611d756a2b48223de80d8e59d7  cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py' \
        'd428b578159d7d2efdc962a16fa168a627e831bd6d96ebec4d8c8c4987156d82  cosmos_policy/modules/cosmos_sampler.py' | sha256sum -c --status

    for asset in "$RC_PINNED_EVAL_CHECKPOINT" "$rc/robocasa_dataset_statistics.json" "$rc/robocasa_t5_embeddings.pkl"; do
        if [[ ! -s "$asset" ]]; then printf 'Missing RoboCasa asset: %s\n' "$asset" >&2; exit 1; fi
    done
    export PYTHONPATH="$runs/robocasa:$PYTHONPATH"
}

compile_scanner() {
    if [[ ! -x "$1" || "$2" -nt "$1" ]]; then
        temp="$1.$$"
        g++ -O3 -march=native -fopenmp "$2" -o "$temp"
        mv "$temp" "$1"
    fi
}

(cd "$runs" && sha256sum --check --quiet checksums.sha256)
case "$study" in
    action-calibration)
        entry="$runs/aloha-action"
        phase="${1:-preflight}"
        if [[ "$phase" == coordinate ]]; then exec "$python" -u "$entry/coordinate.py"; fi
        need_aloha
        if [[ "$phase" == run ]]; then need_gpu_group; fi
        exec "$python" -u "$entry/replay.py" "$phase" --host "$host" --runs "$runs"
        ;;
    single-stage)
        entry="$runs/aloha-single"; script=run
        phase="${1:-preflight}"
        if [[ "$phase" == coordinate ]]; then
            compile_scanner "$entry/search_value" "$entry/search_value.cpp"
            export OMP_NUM_THREADS="${PAPER_SEARCH_THREADS:-12}"
            exec "$python" -u "$entry/coordinate.py"
        fi
        need_aloha
        if [[ "$phase" == run ]]; then need_gpu_group; fi
        exec "$python" -u "$entry/$script.py" "$phase" --host "$host"
        ;;
    reference-redraws)
        need_aloha
        need_gpu_group
        entry="$runs/aloha-reference"
        exec "$python" -u "$entry/replay.py" --host "$host" --output "$entry/output"
        ;;
    robocasa)
        phase="${1:-all}"
        need_robocasa
        case "$phase" in
            preflight) export CUDA_VISIBLE_DEVICES="" ;;
            only|joint|all)
                need_gpu_group
                export CUDA_VISIBLE_DEVICES="$PAPER_GPU_IDS"
                compile_scanner "$runs/robocasa/search_value" "$runs/robocasa/search_value.cpp" ;;
            *) echo 'Expected preflight, only, joint or all' >&2; exit 2 ;;
        esac
        exec "$python" -u "$runs/robocasa/pipeline.py" "$host" "$phase"
        ;;
    diagnostics)
        need_robocasa
        case "${1:?Expected edm, swap or replay}" in
            edm) need_gpu_group; export CUDA_VISIBLE_DEVICES="$PAPER_GPU_IDS" ;;
            swap) : "${PAPER_GPU_IDS:?Set two GPU indices}"; export CUDA_VISIBLE_DEVICES="$PAPER_GPU_IDS" ;;
            replay) export CUDA_VISIBLE_DEVICES="" ;;
            *) exit 2 ;;
        esac
        exec "$python" -u "$runs/diagnostics/$1.py"
        ;;
    *) exit 2 ;;
esac
