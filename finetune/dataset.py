"""Dataset and transforms for OpenEye downstream classification.

Each benchmark dataset ships a ``finetune_labels.csv`` with columns:
    image_path   - image path relative to ``--data_path``
    label        - class name (mapped to an integer index)
    split        - one of ``train`` / ``val`` / ``test``

``--train_size`` < 1 keeps a stratified subsample of the training split (few-shot regimes).
Images use the OpenEye retinal normalization (shared with pretraining / zero-shot).
"""

import os

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from timm.data import create_transform
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from util.datasets import OPENEYE_MEAN, OPENEYE_STD


class FinetuneDataset(Dataset):
    def __init__(self, csv_file, root_dir, split="train", train_size=1.0, transform=None):
        df = pd.read_csv(csv_file)
        # Build the class index from the full CSV so it is identical across splits.
        self.label2idx = {name: i for i, name in enumerate(df["label"].unique().tolist())}

        self.data = df[df["split"] == split]
        if split == "train" and train_size < 1.0:
            self.data, _ = train_test_split(
                self.data, train_size=train_size, random_state=42,
                stratify=self.data["label"],
            )

        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(os.path.join(self.root_dir, row.image_path)).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(self.label2idx[row.label], dtype=torch.int64)
        return image, label


def build_dataset(split, args, train_size=1.0):
    transform = build_transform(split, args)
    return FinetuneDataset(
        csv_file=args.label_path, root_dir=args.data_path,
        split=split, train_size=train_size, transform=transform,
    )


def build_transform(split, args):
    if split == "train":
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation="bicubic",
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=OPENEYE_MEAN,
            std=OPENEYE_STD,
        )
        transform.transforms[0].interpolation = InterpolationMode.BICUBIC
        return transform

    # Evaluation: resize (with crop padding for <=224) then center crop.
    crop_pct = 224 / 256 if args.input_size <= 224 else 1.0
    size = int(args.input_size / crop_pct)
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.input_size),
        transforms.ToTensor(),
        transforms.Normalize(OPENEYE_MEAN, OPENEYE_STD),
    ])
