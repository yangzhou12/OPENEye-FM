"""Dataset for zero-shot evaluation.

Iterates the whole label CSV (no train/val/test split) and returns each image together
with its raw label string, which :mod:`main_zeroshot` maps to output groups via the config's
``disease_mapping``. Images use the OpenEye retinal normalization.
"""

import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from util.datasets import OPENEYE_MEAN, OPENEYE_STD


class ZeroShotDataset(Dataset):
    def __init__(self, csv_file, root_dir, input_size=224, drop_labels=("1-Glaucoma_suspect",)):
        df = pd.read_csv(csv_file)
        if drop_labels:
            df = df[~df["label"].isin(drop_labels)].reset_index(drop=True)
        self.labels = df["label"].astype(str).tolist()
        self.paths = df["image_path"].tolist()
        self.root_dir = root_dir
        # Bilinear square resize matches how OpenEye zero-shot was evaluated upstream
        # (openeye_sign zero-shot dataset / openeye_adapter), so results are reproducible.
        self.transform = transforms.Compose([
            transforms.Resize([input_size, input_size], interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(OPENEYE_MEAN, OPENEYE_STD),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = Image.open(os.path.join(self.root_dir, self.paths[idx])).convert("RGB")
        return self.transform(image), self.labels[idx]
