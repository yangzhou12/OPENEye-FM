"""Build the OpenEye ViT backbone for supervised finetuning / linear probing.

The released ``weights/OpenEye.pth`` bundles the full vision-language model. For supervised
classification we use only the image encoder — a DINOv2 ViT-B/14 with 4 register tokens — and
attach a fresh linear head. :func:`load_openeye_backbone` loads just the ``encoder.*`` weights
(the QFormer / Sentence-BERT keys are ignored) and re-initialises the classifier.
"""

import timm
import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from util.pos_embed import interpolate_pos_embed

# The image encoder inside VitEye (matches the released checkpoint's architecture).
OPENEYE_BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"


def build_model(args):
    """A timm DINOv2 ViT-B/14 with a fresh ``num_classes`` head."""
    return timm.create_model(
        OPENEYE_BACKBONE,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
        img_size=args.input_size,
        dynamic_img_size=True,
    )


def load_openeye_backbone(model, checkpoint_path):
    """Load the OpenEye image-encoder weights into a finetuning ViT.

    The checkpoint stores the encoder under the ``encoder.`` prefix alongside the
    (unused-here) QFormer / Sentence-BERT keys. We keep only the encoder weights, drop the
    classifier/norm tensors whose shape no longer matches, interpolate the position embedding
    if the input size differs, and load non-strictly. The classifier head is then
    re-initialised. Returns the ``load_state_dict`` message.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    encoder = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    if not encoder:
        raise ValueError(f"No 'encoder.*' weights found in {checkpoint_path}")

    model_sd = model.state_dict()
    for k in ("head.weight", "head.bias", "norm.weight", "norm.bias",
              "fc_norm.weight", "fc_norm.bias"):
        if k in encoder and (k not in model_sd or encoder[k].shape != model_sd[k].shape):
            encoder.pop(k)

    interpolate_pos_embed(model, encoder)
    msg = model.load_state_dict(encoder, strict=False)

    # Fresh classifier head for the downstream task.
    trunc_normal_(model.head.weight, std=2e-5)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)
    return msg
