"""Dataset and transforms for OpenEye pretraining.

Expected label CSV columns:
    dataset      - sub-folder under ``--data_path`` that holds the image
    image_path   - image filename (full path = ``<data_path>/<dataset>/<image_path>``)
    label        - stringified list of multi-label disease targets (one entry per class in
                   ``labels/openeye_labels.json``); use ``-100`` for unknown/missing labels so
                   :class:`losses.MyBCE` masks them out.
"""

import os

import pandas as pd
import torch
from PIL import Image
from timm.data import create_transform
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

# Channel mean/std computed from the OpenEye retinal pretraining set.
OPENEYE_MEAN = (0.31561512, 0.20948674, 0.16498742)
OPENEYE_STD = (0.13639495, 0.08581575, 0.08441528)


class OpenEyeDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        data_point = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, data_point.dataset, data_point.image_path)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        label = torch.tensor(eval(data_point.label), dtype=torch.float32)
        return {"image": image, "label": label}


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)
    return OpenEyeDataset(csv_file=args.label_path, root_dir=args.data_path, transform=transform)


def build_transform(is_train, args):
    mean, std = OPENEYE_MEAN, OPENEYE_STD

    if "train" in is_train:
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation="bicubic",
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        transform.transforms[0].interpolation = InterpolationMode.BICUBIC
        return transform

    # Evaluation transform: resize (with crop padding) then center crop.
    crop_pct = 224 / 256 if args.input_size <= 224 else 1.0
    size = int(args.input_size / crop_pct)
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
