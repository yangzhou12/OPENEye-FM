# OPENEye-FM

Official implementation of **“A low-cost and efficient vision-language foundation model with unified disease-sign training for cross-modality assessment and primary eye care.”**

OPENEye-FM is a fundus-based vision-language foundation model trained on **OPENEye-Data**, which contains **242,575 fundus photographs from 37 open-source datasets** with expert-informed disease and sign labels. The model uses unified disease-sign training with textual label descriptions to support disease classification, sign detection, fine-tuning, linear probing, and zero-shot inference.

---

## Highlights

* **Efficient training**: pretraining takes approximately 2 hours on a single A100 GPU.
* **Unified disease-sign learning**: harmonizes heterogeneous fundus labels into a shared disease/sign label space.
* **Vision-language inference**: supports zero-shot disease and sign classification using text descriptions.
* **Released resources**: includes training/evaluation code, OPENEye-Data manifest, label prompts, and OPENEye-FM checkpoint.

---

## Installation

```bash
git clone https://github.com/yangzhou12/OPENEye-FM.git
cd OPENEye-FM

conda create -n openeye python=3.10 -y
conda activate openeye

pip install -r requirements.txt
```

---

## Download Checkpoint

The released checkpoint `OpenEye.pth` is hosted on Hugging Face:

```bash
mkdir -p weights

python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('youngzhou12/OPENEye', 'OpenEye.pth', local_dir='weights')"
```

Alternatively:

```bash
mkdir -p weights
curl -L -o weights/OpenEye.pth \
  https://huggingface.co/youngzhou12/OPENEye/resolve/main/OpenEye.pth
```

All examples below assume the checkpoint is saved as:

```bash
weights/OpenEye.pth
```

---

## Quick Start

### Load the Model

```python
import torch
from models import openeye
from inference import load_openeye_checkpoint

model = openeye.vit_base_dinov2(
    img_size=224,
    num_classes=36,
    drop_path_rate=0.0,
    global_pool="avg",
    dynamic_img_size=True,
)

load_openeye_checkpoint(model, "weights/OpenEye.pth")
model.eval()

x = torch.randn(1, 3, 224, 224)
logits = model(x)
print(logits.shape)  # [1, 36]
```

### Single-Image Inference

```bash
python inference.py --image examples/fundus.jpg --checkpoint weights/OpenEye.pth
```

---

## Data Format

For pretraining, the label CSV should follow the OPENEye-Data format:

| Column       | Description                               |
| ------------ | ----------------------------------------- |
| `image_id`   | Image identifier                          |
| `dataset`    | Dataset folder name                       |
| `modality`   | Imaging modality                          |
| `image_path` | Image path relative to the dataset folder |
| `label`      | 36-dimensional disease label              |
| `syn_label`  | GPT-4o synthetic sign label               |

Unknown labels are marked as `-100` and ignored during loss computation.

The image path is resolved as:

```bash
<data_path>/<dataset>/<image_path>
```

The released manifest is provided at:

```bash
labels/openeye_labels.csv
```

Disease label prompts are provided at:

```bash
labels/openeye_labels.json
```

---

## Pretraining

Edit the data paths in `scripts/run_pretrain.sh`, then run:

```bash
bash scripts/run_pretrain.sh
```

Main entry point:

```bash
main_pretrain.py
```

The model is trained with masked multi-label binary cross-entropy, allowing missing labels to be ignored.

---

## Downstream Fine-Tuning

Fine-tuning uses the OPENEye-FM image encoder and trains a task-specific classification head.

Expected downstream dataset format:

```bash
<DATA_ROOT>/<DATASET_NAME>/
├── finetune_labels.csv
└── images/
```

The `finetune_labels.csv` file should contain:

```csv
image_path,label,split
```

where `split` is one of:

```text
train, val, test
```

Example fine-tuning command:

```bash
python finetune/main_finetune.py \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv \
    --finetune weights/OpenEye.pth \
    --input_size 224 \
    --global_pool avg \
    --epochs 50 \
    --batch_size 16 \
    --blr 5e-3 \
    --layer_decay 0.65 \
    --drop_path 0.2 \
    --use_amp \
    --output_dir outputs/IDRiD \
    --log_dir outputs/IDRiD/logs
```

To evaluate only:

```bash
python finetune/main_finetune.py \
    --eval \
    --resume outputs/IDRiD/checkpoint-best.pth \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv
```

---

## Linear Probing

Linear probing freezes the backbone and trains only the classifier head.

```bash
python finetune/main_finetune.py \
    --linprobe \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv \
    --finetune weights/OpenEye.pth \
    --input_size 224 \
    --global_pool avg \
    --epochs 50 \
    --batch_size 16 \
    --blr 1e-3 \
    --layer_decay 1.0 \
    --drop_path 0.0 \
    --use_amp \
    --output_dir outputs/IDRiD_linprobe \
    --log_dir outputs/IDRiD_linprobe/logs
```

---

## Few-Shot Evaluation

Use `--train_size` to subsample the training split.

```bash
python finetune/main_finetune.py \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv \
    --finetune weights/OpenEye.pth \
    --train_size 0.1 \
    --output_dir outputs/IDRiD_fewshot
```

---

## Zero-Shot Classification

Zero-shot evaluation uses the full vision-language model. Dataset-specific prompts and label mappings are defined in:

```bash
zeroshot/configs/
```

Example:

```bash
python zeroshot/main_zeroshot.py \
    --config zeroshot/configs/FM-Glaucoma.yaml \
    --finetune weights/OpenEye.pth \
    --output_dir outputs/zeroshot \
    --input_size 224 \
    --global_pool avg \
    --use_amp
```

To run all provided zero-shot configurations:

```bash
bash zeroshot/scripts/zeroshot.sh
```

---

## Repository Structure

```bash
OPENEye-FM/
├── main_pretrain.py              # Pretraining entry point
├── engine_pretrain.py            # Pretraining loop
├── inference.py                  # Single-image inference and checkpoint loading
├── losses.py                     # Masked BCE loss
├── models/
│   └── openeye.py                # OPENEye-FM model
├── util/                         # Dataset and training utilities
├── labels/
│   ├── openeye_labels.json       # Disease label prompts
│   ├── openeye_labels.csv        # OPENEye-Data manifest
├── scripts/
│   └── run_pretrain.sh
├── finetune/
│   ├── main_finetune.py
│   └── scripts/
├── zeroshot/
│   ├── main_zeroshot.py
│   ├── configs/
│   └── scripts/
└── weights/
    └── OpenEye.pth
```

---

## Evaluation Outputs

Training and evaluation results are saved under the specified `--output_dir`.

Typical outputs include:

```bash
checkpoint-best.pth
metrics_val.csv
metrics_test.csv
metrics_per_class.csv
```

Reported metrics include AUROC, AUPRC, accuracy, sensitivity, specificity, F1, and Brier score where applicable.

---

## Citation

If you use OPENEye-FM, OPENEye-Data, or this code, please cite:

```bibtex
@article{openeye_fm,
  title   = {A low-cost and efficient vision-language foundation model with unified disease-sign training for cross-modality assessment and primary eye care},
  author  = {Zhou, Yang and Soh, Zhi Da and Yu, Kai and Thakur, Sahil and Bai, Yang and Wei, Hongyu and Lee, Zann and Peng, Qingsheng and Xue, Can Can and Zhou, Jun and Lei, Xiaofeng and Feng, Yanqin and Goh, Rick Siow Mong and Liu, Yong and Cheng, Ching-Yu},
  journal = {Arxiv},
  year    = {2026},
}
```

---

## Disclaimer

OPENEye-FM is intended for research purposes only. It is not approved for clinical diagnosis or treatment decision-making. Clinical deployment requires appropriate validation, regulatory approval, and supervision by qualified healthcare professionals.
