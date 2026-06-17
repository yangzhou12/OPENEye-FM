"""Zero-shot classification with OpenEye.

OpenEye scores an image against a text "book" — one embedding per label prompt — and is
trained with sigmoid BCE, so zero-shot here is per-class sigmoid scoring against a book built
from the target dataset's label descriptions. A per-dataset YAML supplies the prompts and the
label→group mapping:

    disease_book    {disease_name: clinical_description}   # one prompt per book entry
    disease_mapping {dataset_csv_label: group_name}        # ground-truth grouping
    disease_group   {group_name: [disease_book_keys]}      # output columns (probs averaged)
    dataset, data_root, label_path

Example:
    python zeroshot/main_zeroshot.py --config zeroshot/configs/FM-Glaucoma.yaml \
        --finetune weights/OpenEye.pth --output_dir runs/zeroshot --use_amp
"""

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path

# Allow running both as `python zeroshot/main_zeroshot.py` and as a module from the repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from inference import load_openeye_checkpoint
from models import openeye as model_openeye

from dataset import ZeroShotDataset
from engine_zeroshot import per_class_panel

# Output classifier size of the released checkpoint (the disease branch is independent of it).
_CKPT_NUM_CLASSES = len(json.load(open(os.path.join(_REPO_ROOT, "labels", "openeye_labels.json"))))


def get_args():
    p = argparse.ArgumentParser("OpenEye zero-shot evaluation")
    p.add_argument("--config", required=True, help="per-dataset YAML config")
    p.add_argument("--finetune", default=os.path.join(_REPO_ROOT, "weights", "OpenEye.pth"),
                   help="OpenEye checkpoint")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--global_pool", default="avg", choices=["avg", "token"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--use_amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = get_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    disease_book = cfg["disease_book"]
    disease_mapping = cfg["disease_mapping"]
    disease_group = cfg["disease_group"]

    disease_keys = list(disease_book.keys())
    group_names = list(disease_group.keys())
    group_idx = {g: i for i, g in enumerate(group_names)}
    group_indices = [[disease_keys.index(k) for k in disease_group[g]] for g in group_names]

    # Build the model and load the released weights, then encode the dataset prompts into a book.
    model = model_openeye.vit_base_dinov2(
        img_size=args.input_size, num_classes=_CKPT_NUM_CLASSES,
        drop_path_rate=0.0, global_pool=args.global_pool, dynamic_img_size=True,
    )
    epoch, ignored = load_openeye_checkpoint(model, args.finetune)
    model.to(device).eval()
    book = model.encode_prompts([[f"{k}: {disease_book[k]}"] for k in disease_keys]).to(device)
    print(f"[zeroshot] loaded {args.finetune} (epoch {epoch}, ignored {ignored}); "
          f"book={tuple(book.shape)} groups={len(group_names)}")

    dataset = ZeroShotDataset(cfg["label_path"], cfg["data_root"], input_size=args.input_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"[zeroshot] {cfg['dataset']}: {len(dataset)} images")

    def gt_row(raw_label):
        row = torch.zeros(len(group_names))
        names = eval(raw_label) if raw_label.startswith("[") else [raw_label]
        for n in names:
            if n in disease_mapping and disease_mapping[n] in group_idx:
                row[group_idx[disease_mapping[n]]] = 1.0
        return row

    gt_chunks, pred_chunks = [], []
    for images, raw_labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        gt = torch.stack([gt_row(l) for l in raw_labels])
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=args.use_amp):
            logits = model(images, book=book)
            probs = logits.sigmoid()
            group_probs = torch.stack([probs[:, idx].mean(dim=-1) for idx in group_indices], dim=-1)
        gt_chunks.append(gt)
        pred_chunks.append(group_probs.float().cpu())

    gt = torch.cat(gt_chunks).numpy()
    pred = torch.cat(pred_chunks).numpy()

    rows, summary = per_class_panel(gt, pred, group_names)
    print(f"[zeroshot] AUCROC={summary['AUCROC']:.4f} AUCPR={summary['AUCPR']:.4f} "
          f"F1={summary['F1']:.4f} Acc={summary['Acc']:.4f} "
          f"Sens={summary['Sensitivity']:.4f} Spec={summary['Specificity']:.4f}")
    for r in rows:
        print(f"  {r['Class']:>28s}: AUROC={r['AUCROC']:.4f} AUPRC={r['AUCPR']:.4f} F1={r['F1']:.4f}")

    out_dir = Path(args.output_dir) / cfg["dataset"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"Epoch": 0, **summary}]).to_csv(out_dir / "metrics_test.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "metrics_per_class.csv", index=False)
    with open(out_dir / "zeroshot_pred.pkl", "wb") as f:
        pickle.dump({"gt": gt, "probs": pred, "group_names": group_names}, f)
    print(f"[zeroshot] done -> {out_dir}")


if __name__ == "__main__":
    main()
