#!/bin/bash
# Finetune (or linear-probe) OpenEye across the fundus benchmark datasets.
#
#   bash finetune/scripts/finetune.sh            # full finetuning
#   MODE=linprobe bash finetune/scripts/finetune.sh   # linear probing
#
# Datasets live flat under $DATA_ROOT/<name>/ with a finetune_labels.csv inside.
# A free (GPU, slot) is claimed per job via flock so several runs share each GPU.
set -euo pipefail

MODE="${MODE:-finetune}"   # finetune | linprobe
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DATA_ROOT="${DATA_ROOT:-/path/to/Datasets/Finetuning}"
CKPT="${CKPT:-${REPO_ROOT}/weights/OpenEye.pth}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/openeye_${MODE}}"

declare -a seeds=(0 1 42)
declare -a train_sizes=(1.0)

# Mode-specific hyper-parameters.
if [ "$MODE" = "linprobe" ]; then
    declare -a training_params=(--linprobe --epochs 50 --batch_size 16 --blr 1e-3 \
        --layer_decay 1.0 --weight_decay 0.01 --drop_path 0.0 --use_amp)
    SLOTS_PER_GPU="${OPENEYE_SLOTS_PER_GPU:-8}"
else
    declare -a training_params=(--epochs 50 --batch_size 16 --blr 5e-3 \
        --layer_decay 0.65 --weight_decay 0.05 --drop_path 0.2 --use_amp)
    SLOTS_PER_GPU="${OPENEYE_SLOTS_PER_GPU:-2}"
fi

# "<dataset_name> <num_classes>"
declare -a datasets=(
    "APTOS2019 5"
    "Glaucoma_fundus 3"
    "IDRiD 5"
    "JSIEC 39"
    "MESSIDOR2 5"
    "PAPILA 3"
    "FM-AMD 4"
    "FM-DR 5"
    "FM-Glaucoma 3"
    "FM-MMD 5"
)

# --- GPU/slot dispatcher ------------------------------------------------------
if ! command -v flock >/dev/null 2>&1; then echo "ERROR: 'flock' not found."; exit 1; fi
LOCK_DIR="/tmp/openeye_gpu_locks"; mkdir -p "$LOCK_DIR"

if [ -n "${OPENEYE_GPU_IDS:-}" ]; then
    read -r -a GPU_POOL <<< "$OPENEYE_GPU_IDS"
else
    GPU_POOL=( $(seq 0 $(($(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l) - 1))) )
fi
echo "[$MODE] dispatcher: ${#GPU_POOL[@]} GPU(s) — ${GPU_POOL[*]} × ${SLOTS_PER_GPU} slot(s); ckpt=$CKPT"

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
    local pid=$!; exec {fd}>&-     # child inherits the fd → keeps the flock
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

mkdir -p "${OUTPUT_ROOT}/logs"
for seed in "${seeds[@]}"; do
  for train_size in "${train_sizes[@]}"; do
    pct=$(awk -v ts="$train_size" 'BEGIN { printf("%d", ts*100) }')
    out_dir="${OUTPUT_ROOT}/OpenEye_${pct}_seed${seed}_outputs"
    log_dir="${OUTPUT_ROOT}/OpenEye_${pct}_seed${seed}_logs"
    for dataset in "${datasets[@]}"; do
        read -r name ncls <<< "$dataset"
        cmd="python ${REPO_ROOT}/finetune/main_finetune.py ${training_params[*]} \
            --global_pool avg --input_size 224 \
            --task ${name} --nb_classes ${ncls} \
            --data_path ${DATA_ROOT}/${name} \
            --label_path ${DATA_ROOT}/${name}/finetune_labels.csv \
            --train_size ${train_size} --seed ${seed} \
            --finetune ${CKPT} --output_dir ${out_dir} --log_dir ${log_dir}"
        while true; do
            while :; do slot_pair=$(claim_free_slot) && break; reap_one; done
            read -r gpu_id slot_id <<< "$slot_pair"
            if launch_on_slot "$gpu_id" "$slot_id" \
                  "${OUTPUT_ROOT}/logs/${name}_${pct}_seed${seed}.log" $cmd; then
                echo "[$MODE pct=$pct seed=$seed] ${name} (cls=${ncls}) -> GPU ${gpu_id} slot ${slot_id}"; break
            fi
            sleep 0.05
        done
    done
  done
done
wait
echo "[$MODE] all runs complete. Logs: ${OUTPUT_ROOT}/logs/"
