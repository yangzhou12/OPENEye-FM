"""Load the released OpenEye checkpoint and run inference on a fundus image.

Example:
    python inference.py --checkpoint /path/to/OpenEye.pth --image fundus.jpg
"""

import argparse
import json
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from models import openeye as model_openeye
from util.datasets import OPENEYE_MEAN, OPENEYE_STD

_HERE = os.path.dirname(os.path.abspath(__file__))
_LABELS_DIR = os.path.join(_HERE, "labels")
_DEFAULT_LABEL_JSON = os.path.join(_LABELS_DIR, "openeye_labels.json")
_DEFAULT_CKPT = os.path.join(_HERE, "weights", "OpenEye.pth")


def load_openeye_checkpoint(model, ckpt_path, map_location="cpu"):
    """Load the OpenEye checkpoint into ``model``.

    The bundled ``OpenEye.pth`` holds the model's complete state — the disease branch
    plus the frozen ``sent_bert`` text encoder (renamed from the original checkpoint's older
    ``auto_model`` key) — so it loads with no missing and no unexpected keys. ``strict=False``
    is used only so the original training checkpoint also loads (its extra sign-branch /
    auxiliary keys are then reported as ``ignored``).
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    result = model.load_state_dict(state, strict=False)
    leftover_missing = [k for k in result.missing_keys if not k.startswith("sent_bert")]
    assert not leftover_missing, f"model incompletely loaded: {leftover_missing}"
    ignored = len(result.unexpected_keys)
    return ckpt.get("epoch"), ignored


def build_eval_transform(input_size=224):
    crop_pct = 224 / 256 if input_size <= 224 else 1.0
    size = int(input_size / crop_pct)
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(OPENEYE_MEAN, OPENEYE_STD),
    ])


def main():
    parser = argparse.ArgumentParser("OpenEye inference")
    parser.add_argument("--checkpoint", default=_DEFAULT_CKPT)
    parser.add_argument("--image", required=True, help="path to a fundus image")
    parser.add_argument("--bert_cache_dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--topk", default=5, type=int)
    args = parser.parse_args()

    with open(_DEFAULT_LABEL_JSON) as f:
        class_names = list(json.load(f).keys())

    device = torch.device(args.device)
    model = model_openeye.vit_base_dinov2(
        img_size=args.input_size,
        num_classes=len(class_names),
        drop_path_rate=0.0,
        global_pool="avg",
        dynamic_img_size=True,
        bert_cache_dir=args.bert_cache_dir,
    )
    epoch, ignored = load_openeye_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    status = "loaded cleanly (no missing/unexpected keys)" if ignored == 0 \
        else f"ignored {ignored} extra key(s) from the original training checkpoint"
    print(f"Loaded OpenEye checkpoint (epoch {epoch}); {status}.")

    image = Image.open(args.image).convert("RGB")
    x = build_eval_transform(args.input_size)(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
    probs = logits.sigmoid()[0]

    k = min(args.topk, len(class_names))
    top = torch.topk(probs, k)
    print(f"\nTop-{k} predictions:")
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {class_names[idx]:<35s} {score:.3f}")


if __name__ == "__main__":
    main()
