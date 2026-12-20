# OPENEye-FM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-OPENEye--FM-yellow)](https://huggingface.co/youngzhou12/OPENEye-FM)

Official code for **"A unified disease-sign vision language foundation model for efficient
ophthalmic adaptation"** (under review).

OPENEye-FM is a vision-language foundation model for colour fundus photographs, trained on
**OPENEye-Data**: 233,651 images from 37 open-source datasets whose 182 original annotations were
harmonised into 36 disease and sign labels. It supports classification, fine-tuning, linear probing,
few-shot and zero-shot inference, and was pretrained in about 2 hours on one NVIDIA A100 GPU.

| Evaluation (paper) | AUC | F1 |
| ------------------ | --- | -- |
| 11 disease classification tasks, mean | 93.2% | 65.3% |
| Zero-shot disease detection, mean | 89.8% | 55.0% |

## Setup

```bash
git clone https://github.com/yangzhou12/OPENEye-FM.git && cd OPENEye-FM
conda create -n openeye python=3.11 -y && conda activate openeye
pip install -r requirements.txt

mkdir -p weights
curl -L -o weights/OpenEye.pth https://huggingface.co/youngzhou12/OPENEye-FM/resolve/main/OpenEye.pth
```

Tested with PyTorch 2.7.1 (CUDA 12.6), timm 1.0.20 and sentence-transformers 5.5.0.

## Quick Start

After Setup, run this from the repository root. It scores the sample image
`examples/IDRiD_362.jpg` zero-shot against four conditions described in text:

```python
import json, torch
from PIL import Image
from models import openeye
from inference import load_openeye_checkpoint, build_eval_transform

model = openeye.vit_base_dinov2().eval()
load_openeye_checkpoint(model, "weights/OpenEye.pth")

text = json.load(open("labels/openeye_labels.json"))  # label -> description; any text works
classes = ["normal", "diabetic retinopathy", "glaucoma", "amd"]
book = model.encode_prompts([[f"{c}: {text[c]}"] for c in classes])

image = build_eval_transform()(Image.open("examples/IDRiD_362.jpg").convert("RGB"))[None]
with torch.no_grad():
    scores = model(image, book=book).sigmoid()[0]
print({c: round(s, 3) for c, s in zip(classes, scores.tolist())})
```

```text
{'normal': 0.001, 'diabetic retinopathy': 0.944, 'glaucoma': 0.056, 'amd': 0.0}
```

Swap in your own image or class descriptions. Scores are independent sigmoids, so compare them
rather than expecting them to sum to 1. To rank all 36 training labels instead:

```bash
python inference.py --image examples/IDRiD_362.jpg
```

Sample image: `IDRiD_362` from the [Indian Diabetic Retinopathy Image Dataset](https://idrid.grand-challenge.org/)
(Porwal et al., 2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); cropped and resized.

## Model

| Component | Details |
| --------- | ------- |
| Image encoder | ViT-B/14 with 4 registers, initialised from DINOv2 ([`vit_base_patch14_reg4_dinov2.lvd142m`](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m)) |
| Text encoder | Sentence-BERT [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), frozen |
| Input / output | 224 × 224 colour fundus photograph → 36 label logits |
| Training | Masked multi-label BCE on OPENEye-Data human labels; unknown labels ignored |

<details>
<summary><b>The 36 labels (output order)</b></summary>

0. abnormal
1. amd
2. arteriosclerotic retinopathy
3. blood vessel abnormalities
4. central serous retinopathy
5. choroidal neovascularization
6. diabetes
7. diabetic retinopathy
8. drusen
9. glaucoma
10. hard exudates
11. hemorrhage
12. hypertension
13. hypertensive retinopathy
14. laser scar
15. macular edema
16. media opacity
17. microaneurysms
18. mild diabetic retinopathy
19. moderate diabetic retinopathy
20. myopic macular degeneration
21. nevus
22. optic disc cupping
23. optic disc edema
24. optic disc pallor
25. papilledema
26. proliferative diabetic retinopathy
27. pseudopapilledema
28. retinal artery occlusion
29. retinal detachment
30. retinitis
31. severe diabetic retinopathy
32. soft exudates
33. tessellation
34. ungradable
35. normal

</details>

## OPENEye-Data

We release the labels; the images stay with their sources. `labels/openeye_labels.csv` has one row
per image:

| Column | Description |
| ------ | ----------- |
| `image_id`, `dataset`, `modality` | Image identifier, dataset name, modality |
| `label` | 36 disease and sign labels; `-100` = unknown |
| `syn_label` | GPT-4o sign labels for the paper's OPENEye-Syn variant; not used by the released model |
| `image_path` | Path under `<data_path>/<dataset>/` |
| `source_path` | Path inside the dataset's public download |

<details>
<summary><b>The 37 source datasets</b></summary>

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

Counts can be lower than in the sources because noisy images were removed. Each source's licence
applies to its images; several are non-commercial and LAG may not be redistributed.

### Rebuild the images

1. Download each dataset from the table. BRSET needs PhysioNet credentialing, JustRAIGS Grand
   Challenge registration, AGAR300 an IEEE DataPort login, LAG a password from its authors and
   ScarDat a request form. For PARAGUAYv3 take `V03.zip`.
2. Unpack each into `raw/<dataset>/`, named as in the `dataset` column, including nested archives
   (all `JustRAIGS_Train_*.zip`, VEIRC's `.7z` parts).
3. Run:

```bash
python scripts/build_openeye_data.py --raw_root raw --data_path /path/to/OPENEye-Data
```

The script finds each image by `source_path`, converts formats where needed, and lists anything
missing in `missing.csv`. Options: `--check` (test only), `--datasets A B` (subset),
`--raw NAME=PATH` (download elsewhere; ORIGA and REFUGE share one Kaggle download, so pass it for
both), `--link` (hard-link instead of copy). Rebuilt images match ours in content; resolution and
encoding may differ.

## Training and Evaluation

**Pretraining.** Save the DINOv2 initialisation, then run the recipe (10 epochs, 224 px):

```bash
python -c "import timm, torch; torch.save(timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', \
pretrained=True).state_dict(), 'weights/dinov2_reg4.pth')"

DATA_ROOT=/path/to/OPENEye-Data BACKBONE_CKPT=weights/dinov2_reg4.pth \
LABEL_CSV=labels/openeye_labels.csv OUTPUT_DIR=output/openeye NPROC=4 bash scripts/run_pretrain.sh
```

**Downstream tasks.** Each dataset needs `<DATA_ROOT>/<name>/finetune_labels.csv`
(`image_path,label,split`, split = train/val/test) and its images.

```bash
python finetune/main_finetune.py --task IDRiD --nb_classes 5 \
    --data_path <DATA_ROOT>/IDRiD --label_path <DATA_ROOT>/IDRiD/finetune_labels.csv \
    --finetune weights/OpenEye.pth --input_size 224 --global_pool avg \
    --epochs 50 --batch_size 16 --blr 5e-3 --layer_decay 0.65 --drop_path 0.2 \
    --use_amp --output_dir outputs
```

| Mode | Change to the command above |
| ---- | --------------------------- |
| Linear probing | add `--linprobe`; use `--blr 1e-3 --layer_decay 1.0 --drop_path 0.0` |
| Few-shot | add `--train_size 0.1` (fraction of the training split) |
| Evaluate only | `--eval --resume outputs/IDRiD/checkpoint-best.pth` instead of `--finetune` |

Results go to `<output_dir>/<task>/`: `checkpoint-best.pth`, `metrics_val.csv`, `metrics_test.csv`
(AUROC, AUPRC, accuracy, sensitivity, specificity, F1, Brier score), `model_pred.pkl` and
`confusion_matrix_test.jpg`.

**Zero-shot.** Set `data_root` and `label_path` in a config under `zeroshot/configs/` (`IDRiD.yaml`
is public; `FM-*.yaml` are private SEED sets, kept as format examples), then:

```bash
python zeroshot/main_zeroshot.py --config zeroshot/configs/IDRiD.yaml \
    --finetune weights/OpenEye.pth --input_size 224 --global_pool avg --use_amp \
    --output_dir outputs/zeroshot
```

## License and Acknowledgements

Code and weights are released under the [MIT License](LICENSE). OPENEye-FM builds on
[DINOv2](https://github.com/facebookresearch/dinov2),
[timm](https://github.com/huggingface/pytorch-image-models),
[Sentence-Transformers](https://www.sbert.net) and [MAE](https://github.com/facebookresearch/mae).
We thank the creators of the 37 public datasets.

## Citation

```bibtex
@misc{zhou2026openeyefm,
  title  = {A unified disease-sign vision language foundation model for efficient ophthalmic adaptation},
  author = {Zhou, Yang and Soh, Zhi Da and Yu, Kai and Thakur, Sahil and Bai, Yang and Wei, Hongyu and Lee, Zann and Peng, Qingsheng and Xue, Can Can and Zhou, Jun and Lei, Xiaofeng and Feng, Yangqin and Goh, Rick Siow Mong and Liu, Yong and Cheng, Ching-Yu},
  year   = {2026},
  note   = {Under review}
}
```

**Disclaimer.** For research use only; not approved for clinical diagnosis or treatment decisions.
