#!/bin/bash
# Run OpenEye zero-shot evaluation across every config in zeroshot/configs/.
# One job per config; a free (GPU, slot) is claimed per job via flock.
#
#   bash zeroshot/scripts/zeroshot.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="${CKPT:-${REPO_ROOT}/weights/OpenEye.pth}"
CONFIG_DIR="${CONFIG_DIR:-${REPO_ROOT}/zeroshot/configs}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/openeye_zeroshot}"
SLOTS_PER_GPU="${OPENEYE_SLOTS_PER_GPU:-4}"

if ! command -v flock >/dev/null 2>&1; then echo "ERROR: 'flock' not found."; exit 1; fi
LOCK_DIR="/tmp/openeye_gpu_locks"; mkdir -p "$LOCK_DIR" "${OUTPUT_DIR}/logs"

if [ -n "${OPENEYE_GPU_IDS:-}" ]; then
    read -r -a GPU_POOL <<< "$OPENEYE_GPU_IDS"
else
    GPU_POOL=( $(seq 0 $(($(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l) - 1))) )
fi
echo "[zeroshot] dispatcher: ${#GPU_POOL[@]} GPU(s) — ${GPU_POOL[*]} × ${SLOTS_PER_GPU} slot(s); ckpt=$CKPT"

declare -A slot_count pid_gpu

claim_free_slot() {
    local g k
    for g in "${GPU_POOL[@]}"; do
        (( ${slot_count[$g]:-0} >= SLOTS_PER_GPU )) && continue
        for k in $(seq 0 $((SLOTS_PER_GPU - 1))); do
            if ( flock -n 9 ) 9>"$LOCK_DIR/gpu_${g}_${k}.lock"; then echo "$g $k"; return 0; fi
        done
    done
    return 1
}

launch_on_slot() {
    local g="$1" k="$2" log="$3"; shift 3
    local fd; exec {fd}>"$LOCK_DIR/gpu_${g}_${k}.lock"
    flock -n "$fd" || { exec {fd}>&-; return 1; }
    ( exec env CUDA_VISIBLE_DEVICES="$g" "$@" >>"$log" 2>&1 ) &
    local pid=$!; exec {fd}>&-
    slot_count[$g]=$(( ${slot_count[$g]:-0} + 1 )); pid_gpu[$pid]=$g
}

reap_one() {
    wait -n
    local pid
    for pid in "${!pid_gpu[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            slot_count[${pid_gpu[$pid]}]=$(( ${slot_count[${pid_gpu[$pid]}]} - 1 ))
            unset 'pid_gpu['"$pid"']'; return 0
        fi
    done
}

for config in "${CONFIG_DIR}"/*.yaml; do
    name="$(basename "${config}" .yaml)"
    cmd="python ${REPO_ROOT}/zeroshot/main_zeroshot.py \
        --config ${config} --finetune ${CKPT} \
        --output_dir ${OUTPUT_DIR} --input_size 224 --global_pool avg \
        --batch_size 64 --num_workers 8 --use_amp"
    while true; do
        while :; do slot_pair=$(claim_free_slot) && break; reap_one; done
        read -r gpu_id slot_id <<< "$slot_pair"
        if launch_on_slot "$gpu_id" "$slot_id" "${OUTPUT_DIR}/logs/${name}.log" $cmd; then
            echo "[zeroshot] ${name} -> GPU ${gpu_id} slot ${slot_id}"; break
        fi
        sleep 0.05
    done
done
wait
echo "[zeroshot] all configs complete. Logs: ${OUTPUT_DIR}/logs/"
