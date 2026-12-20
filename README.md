# OPENEye-FM

OPENEye-FM is a fundus-based vision-language foundation model trained on **OPENEye-Data**, which contains **233,651 fundus photographs from 37 open-source datasets** with disease and sign labels. The model uses unified disease-sign training with textual label descriptions to support disease classification, sign detection, fine-tuning, linear probing, and zero-shot inference.

---

## Highlights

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
hf_hub_download('youngzhou12/OPENEye-FM', 'OpenEye.pth', local_dir='weights')"
```

Alternatively:

```bash
mkdir -p weights
curl -L -o weights/OpenEye.pth \
  https://huggingface.co/youngzhou12/OPENEye-FM/resolve/main/OpenEye.pth
```

All examples below assume the checkpoint is saved as:

```bash
weights/OpenEye.pth
```

---

## Quick Start

<details>
<summary><b>Show usage</b></summary>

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

</details>

---

## Data Format

For pretraining, the label CSV should follow the OPENEye-Data format:

| Column        | Description                                                      |
| ------------- | --------------------------------------------------------------- |
| `image_id`    | Image identifier                                                |
| `dataset`     | Dataset folder name                                             |
| `modality`    | Imaging modality                                                |
| `label`       | 36-dimensional disease label                                    |
| `syn_label`   | GPT-4o synthetic sign label                                     |
| `image_path`  | Image path relative to the dataset folder                       |
| `source_path` | Path of the image inside its public download                     |

Unknown labels are marked as `-100` and ignored during loss computation.

We release only the labels. To rebuild the images from their public sources, see
[Reconstruct OPENEye-Data](#reconstruct-openeye-data).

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

## Pretraining Datasets (OPENEye-Data)

OPENEye-Data assembles **233,651 fundus photographs from 37 open-source datasets**, listed
alphabetically below. Image counts are the per-dataset totals in the released manifest
`labels/openeye_labels.csv`, and each name links to its public source.

<details>
<summary><b>Show all 37 datasets</b></summary>

| Dataset | Images | Source | Dataset | Images | Source |
| ------- | -----: | ------ | ------- | -----: | ------ |
| [ACRIMA](https://figshare.com/s/c2d31f850af14c5b5232?file=14137700) | 701 | figshare | [AGAR300](https://ieee-dataport.org/open-access/diabetic-retinopathy-fundus-image-datasetagar300) | 27 | IEEE DataPort |
| [AIROGS-light-V2](https://www.kaggle.com/datasets/deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2) | 9,506 | Kaggle | [BEH](https://github.com/mirtanvirislam/Deep-Learning-Based-Glaucoma-Detection-with-Cropped-Optic-Cup-and-Disc-and-Blood-Vessel-Segmentation/tree/master/Dataset) | 624 | GitHub |
| [BRSET](https://physionet.org/content/brazilian-ophthalmological/1.0.0/) | 16,257 | PhysioNet | [CHAKSU](https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135) | 1,345 | figshare |
| [DeepDRiD](https://github.com/deepdrdoc/DeepDRiD) | 1,599 | GitHub | [DiDR](https://www.kaggle.com/datasets/pkdarabi/diagnosis-of-diabetic-retinopathy) | 2,838 | Kaggle |
| [DR1-2](https://figshare.com/articles/dataset/Advancing_Bag_of_Visual_Words_Representations_for_Lesion_Classification_in_Retinal_Images/953671?file=6502302) | 1,077 | figshare | [DRIONS-DB](http://www.ia.uned.es/~ejcarmona/DRIONS-DB.html) | 110 | UNED |
| [Drishti-GS](https://www.kaggle.com/datasets/lokeshsaipureddi/drishtigs-retina-dataset-for-onh-segmentation) | 101 | Kaggle | [E-ophta](https://www.adcis.net/en/third-party/e-ophtha/) | 201 | ADCIS |
| [EYEPACS](https://www.kaggle.com/c/diabetic-retinopathy-detection/data) | 34,850 | Kaggle | [G1020](https://www.kaggle.com/datasets/kiamahmed/glaucoma-fundus-imaging-g1020-splitted) | 1,017 | Kaggle |
| [GRAPE](https://springernature.figshare.com/collections/GRAPE_A_multi-modal_glaucoma_dataset_of_follow-up_visual_field_and_fundus_images_for_glaucoma_management/6406319/1) | 630 | figshare | [HRF](http://www5.cs.fau.de/research/data/fundus-images/) | 45 | FAU |
| [JICHI](https://figshare.com/articles/figure/Davis_Grading_of_One_and_Concatenated_Figures/4879853/1) | 9,927 | figshare | [JustRAIGS](https://justraigs.grand-challenge.org/dataset/) | 101,180 | Grand Challenge |
| [KEH](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/1YRRAC) | 1,544 | Harvard Dataverse | [LAG](https://github.com/smilell/AG-CNN) | 4,850 | GitHub |
| [Modified_MuReD](https://www.kaggle.com/datasets/abhirampolisetti/modified-mured) | 10,973 | Kaggle | [MuReD](https://www.kaggle.com/datasets/abhirampolisetti/multi-label-retinal-disease-mured-dataset) | 2,193 | Kaggle |
| [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) | 6,315 | Kaggle | [OIA-DDR](https://github.com/nkicsl/DDR-dataset) | 13,294 | GitHub |
| [ORIGA](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets) | 650 | Kaggle | [Papilledema](https://www.kaggle.com/datasets/shashwatwork/identification-of-pseudopapilledema) | 1,365 | Kaggle |
| [PARAGUAYv3](https://zenodo.org/records/4891308) | 1,425 | Zenodo | [REFUGE](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets) | 1,200 | Kaggle |
| [RIM-ONE](https://github.com/miag-ull/rim-one-dl) | 476 | GitHub | [ROC](http://webeye.ophth.uiowa.edu/ROC/) | 100 | Univ. of Iowa |
| [ROD](https://www.kaggle.com/datasets/gracemariabinu/retinal-occlusion-dataset) | 281 | Kaggle | [ScarDat](https://github.com/li-xirong/fundus10k) | 996 | GitHub |
| [sjchoi86-HRF](https://github.com/TheBeastCoding/glaucoma-dataset-metadata) | 601 | GitHub | [SUSTech-SYSU](https://www.kaggle.com/datasets/mariaherrerot/the-sustechsysu-dataset) | 1,151 | Kaggle |
| [ToxoFundus](https://www.kaggle.com/datasets/nafin59/ocular-toxoplasmosis-fundus-images-dataset) | 407 | Kaggle | [VEIRC](https://github.com/ProfMKD/Glaucoma-dataset) | 364 | GitHub |
| [VietAI](https://www.kaggle.com/competitions/vietai-advance-retinal-disease-detection-2020/data) | 3,431 | Kaggle | | | |

</details>

> Some links point to public mirrors of the original release.

> **Note:** Per-dataset image counts may differ from the original source datasets. We applied
> filtering to remove some noisy or low-quality images, so the totals above reflect the curated
> OPENEye-Data rather than the full source releases.

---

## Reconstruct OPENEye-Data

We release the labels only. To rebuild the images:

1. **Download** each dataset from the source linked in the table above. Some sources ask for an
   account or a data-use agreement first: BRSET (PhysioNet credentialing), JustRAIGS (Grand
   Challenge registration), AGAR300 (IEEE DataPort login), LAG (the download password is
   requested from the authors, see their repository) and ScarDat (request form).
   For PARAGUAYv3, download `V03.zip` (version 0.3). ORIGA and REFUGE come from the same Kaggle
   download: unpack it once and pass it for both, e.g. `--raw ORIGA=PATH REFUGE=PATH`.
2. **Unpack** each download into its own folder under one root, named exactly as in the `dataset`
   column. Extra parent folders created by unpacking are fine, but nested archives must be unpacked
   too (for example all six `JustRAIGS_Train_*.zip`, or VEIRC's `.7z` parts).

   ```
   raw/
   ├── ACRIMA/
   ├── AGAR300/
   ├── ...
   └── VietAI/
   ```

3. **Build** the dataset:

   ```bash
   python scripts/build_openeye_data.py --raw_root raw --data_path /path/to/OPENEye-Data
   ```

The script finds each image in its download through `source_path` and writes it to
`<data_path>/<dataset>/<image_path>`, converting the file format where the release uses another one
(for example PNG or TIFF to JPEG). It prints a per-dataset table of found and missing images and
lists anything it could not find in `<data_path>/missing.csv`. Re-running it skips images that are
already written.

| Option | Use |
| ------ | --- |
| `--check` | Test your downloads without writing anything |
| `--datasets A B` | Build only these datasets |
| `--raw DATASET=PATH` | Read a dataset from another folder |
| `--link` | Hard-link unchanged files instead of copying them |

Pass the same `--data_path` to pretraining. Rebuilt images have the same content as the images we
trained on, but their resolution and encoding can differ from our copies; the pretraining
transforms resize every input.

---

## Pretraining

<details>
<summary><b>Show commands</b></summary>

Edit the data paths in `scripts/run_pretrain.sh`, then run:

```bash
bash scripts/run_pretrain.sh
```

Main entry point:

```bash
main_pretrain.py
```

The model is trained with masked multi-label binary cross-entropy, allowing missing labels to be ignored.

</details>

---

## Downstream Fine-Tuning

<details>
<summary><b>Show commands</b></summary>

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
    --output_dir outputs \
    --log_dir outputs/IDRiD/logs
```

> The checkpoint is written to `<output_dir>/<task>/checkpoint-best.pth` — i.e.
> `outputs/IDRiD/checkpoint-best.pth` for the command above.

To evaluate a finetuned checkpoint only:

```bash
python finetune/main_finetune.py \
    --eval \
    --resume outputs/IDRiD/checkpoint-best.pth \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv
```

</details>

---

## Linear Probing

<details>
<summary><b>Show commands</b></summary>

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
    --output_dir outputs_linprobe \
    --log_dir outputs_linprobe/IDRiD/logs
```

</details>

---

## Few-Shot Evaluation

<details>
<summary><b>Show commands</b></summary>

Use `--train_size` to subsample the training split.

```bash
python finetune/main_finetune.py \
    --task IDRiD \
    --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD \
    --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv \
    --finetune weights/OpenEye.pth \
    --train_size 0.1 \
    --output_dir outputs_fewshot
```

</details>

---

## Zero-Shot Classification

<details>
<summary><b>Show commands</b></summary>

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

</details>

---

## Repository Structure

<details>
<summary><b>Show repository layout</b></summary>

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
│   ├── build_openeye_data.py     # Rebuild OPENEye-Data from the public sources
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

</details>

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
  journal = {Under Review in the Lancet Digital Health},
  year    = {2026},
}
```

---

## Disclaimer

OPENEye-FM is intended for research purposes only. It is not approved for clinical diagnosis or treatment decision-making. Clinical deployment requires appropriate validation, regulatory approval, and supervision by qualified healthcare professionals.
