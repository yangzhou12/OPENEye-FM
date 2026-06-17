#!/usr/bin/env bash
# OpenEye pretraining (DINOv2 ViT-B/14, 36 disease classes).
# Override the paths below for your machine.
set -euo pipefail

# --- Paths (edit these) ---------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-/path/to/OpenEye_Source/Datasets/Pretraining}"
BACKBONE_CKPT="${BACKBONE_CKPT:-/path/to/Backbone_Ckpts/vit_base_patch14_reg4_dinov2.lvd142m}"
LABEL_CSV="${LABEL_CSV:-/path/to/openeye_labels.csv}"   # CSV whose 'label' column has 36 entries
OUTPUT_DIR="${OUTPUT_DIR:-./output/openeye}"
NPROC="${NPROC:-4}"

TOKENIZERS_PARALLELISM=true torchrun --nproc_per_node="${NPROC}" main_pretrain.py \
    --model vit_base_dinov2 \
    --global_pool avg \
    --input_size 224 \
    --batch_size 64 \
    --world_size 1 \
    --epochs 10 \
    --warmup_epochs 2 \
    --lr 1e-4 \
    --layer_decay 0.8 \
    --weight_decay 0.05 \
    --drop_path 0.2 \
    --nb_classes 36 \
    --nc_classes 1 \
    --finetune "${BACKBONE_CKPT}" \
    --data_path "${DATA_ROOT}" \
    --label_path "${LABEL_CSV}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_workers 16 \
    --use_amp
