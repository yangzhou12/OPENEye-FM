"""Finetune (or linear-probe) the OpenEye backbone on a downstream classification dataset.

The DINOv2 ViT-B/14 image encoder is loaded from the released ``OpenEye.pth`` and a fresh
linear head is trained. ``--linprobe`` freezes the backbone and trains the head only.

Example:
    python finetune/main_finetune.py \
        --task IDRiD --nb_classes 5 \
        --data_path /data/Finetuning/IDRiD \
        --label_path /data/Finetuning/IDRiD/finetune_labels.csv \
        --finetune weights/OpenEye.pth \
        --output_dir runs/idrid --log_dir runs/idrid/logs --use_amp
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

# Allow running both as `python finetune/main_finetune.py` and as a module from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from torch.utils.tensorboard import SummaryWriter

import util.lr_decay as lrd
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from dataset import build_dataset
from engine_finetune import evaluate, train_one_epoch
from models_vit import build_model, load_openeye_backbone


def get_args_parser():
    parser = argparse.ArgumentParser("OpenEye finetuning", add_help=False)
    parser.add_argument("--batch_size", default=16, type=int, help="batch size per GPU")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--accum_iter", default=1, type=int, help="gradient accumulation steps")

    # Model
    parser.add_argument("--input_size", default=224, type=int)
    parser.add_argument("--drop_path", type=float, default=0.2)
    parser.add_argument("--global_pool", default="avg", type=str, choices=["avg", "token"])

    # Optimizer
    parser.add_argument("--clip_grad", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=None, help="absolute lr (overrides blr)")
    parser.add_argument("--blr", type=float, default=5e-3,
                        help="base lr: absolute_lr = blr * total_batch_size / 256")
    parser.add_argument("--layer_decay", type=float, default=0.65,
                        help="layer-wise lr decay (BEiT/ELECTRA); use 1.0 for linear probing")
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--use_amp", action="store_true")

    # Augmentation
    parser.add_argument("--color_jitter", type=float, default=None)
    parser.add_argument("--aa", type=str, default="rand-m9-mstd0.5-inc1", help="AutoAugment policy")
    parser.add_argument("--smoothing", type=float, default=0.1, help="label smoothing")
    parser.add_argument("--reprob", type=float, default=0.25, help="random erase prob")
    parser.add_argument("--remode", type=str, default="pixel")
    parser.add_argument("--recount", type=int, default=1)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--cutmix", type=float, default=0.0)
    parser.add_argument("--cutmix_minmax", type=float, nargs="+", default=None)
    parser.add_argument("--mixup_prob", type=float, default=1.0)
    parser.add_argument("--mixup_switch_prob", type=float, default=0.5)
    parser.add_argument("--mixup_mode", type=str, default="batch")

    # Finetuning
    parser.add_argument("--finetune", default="weights/OpenEye.pth", type=str,
                        help="OpenEye checkpoint to load the backbone from")
    parser.add_argument("--linprobe", action="store_true",
                        help="freeze the backbone and train the classifier head only")
    parser.add_argument("--eval", action="store_true", help="evaluate a finetuned checkpoint only")
    parser.add_argument("--resume", default="", type=str,
                        help="finetuned checkpoint to evaluate with --eval "
                             "(defaults to <output_dir>/<task>/checkpoint-best.pth)")

    # Dataset
    parser.add_argument("--task", default="", type=str, help="dataset name (output subfolder)")
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--label_path", required=True, type=str)
    parser.add_argument("--nb_classes", required=True, type=int)
    parser.add_argument("--train_size", type=float, default=1.0,
                        help="fraction of the training split to use (few-shot)")

    parser.add_argument("--output_dir", default="./output_dir")
    parser.add_argument("--log_dir", default="./log_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument("--pin_mem", action="store_true", default=True)

    # Distributed
    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://")
    return parser


def build_loader(dataset, args, shuffle, drop_last):
    sampler = torch.utils.data.RandomSampler(dataset) if shuffle \
        else torch.utils.data.SequentialSampler(dataset)
    return torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=drop_last, persistent_workers=args.num_workers > 0,
    )


def main(args):
    misc.init_distributed_mode(args)
    print("{}".format(args).replace(", ", ",\n"))
    device = torch.device(args.device)

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    if args.linprobe:
        args.mixup, args.cutmix, args.cutmix_minmax = 0.0, 0.0, None
        args.aa = None

    dataset_train = build_dataset("train", args, train_size=args.train_size)
    dataset_val = build_dataset("val", args)
    dataset_test = build_dataset("test", args)

    data_loader_train = build_loader(dataset_train, args, shuffle=True, drop_last=True)
    data_loader_val = build_loader(dataset_val, args, shuffle=False, drop_last=False)
    data_loader_test = build_loader(dataset_test, args, shuffle=False, drop_last=False)

    log_writer = None
    if misc.is_main_process() and args.log_dir and not args.eval:
        log_dir = os.path.join(args.log_dir, args.task)
        os.makedirs(log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=log_dir)

    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0 or args.cutmix_minmax is not None:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    model = build_model(args)
    if args.finetune and not args.eval:
        msg = load_openeye_backbone(model, args.finetune)
        print(f"Loaded backbone from {args.finetune}: {msg}")
        backbone_missing = [k for k in msg.missing_keys if not (k.startswith("head") or "fc_norm" in k)]
        assert not backbone_missing, f"backbone not fully loaded, missing: {backbone_missing}"

    if args.linprobe:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("head")

    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"number of trainable params (M): {n_parameters / 1e6:.2f}")

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
    print(f"actual lr: {args.lr:.2e} | effective batch size: {eff_batch_size}")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # Layer-wise lr decay (linear probing passes layer_decay=1.0, so all groups share the lr).
    param_groups = lrd.param_groups_lrd(
        model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler(args)

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    print(f"criterion = {criterion}")

    output_dir = os.path.join(args.output_dir, args.task)
    os.makedirs(output_dir, exist_ok=True)
    best_ckpt_path = os.path.join(output_dir, "checkpoint-best.pth")

    if args.eval:
        ckpt_path = args.resume or best_ckpt_path
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"--eval needs a finetuned checkpoint; none found at {ckpt_path}. "
                "Pass --resume <path/to/checkpoint-best.pth>.")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if "model" in checkpoint else checkpoint
        model_without_ddp.load_state_dict(state)
        print(f"[eval] Loaded finetuned checkpoint from {ckpt_path}")
        evaluate(data_loader_test, model, device, output_dir, 0, "test", args.nb_classes)
        return

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_auc = 0.0
    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            loss_scaler, args.clip_grad, mixup_fn, log_writer=log_writer, args=args)

        val_stats, val_auc = evaluate(data_loader_val, model, device, output_dir,
                                      epoch, "val", args.nb_classes)
        if val_auc > max_auc:
            max_auc = val_auc
            if misc.is_main_process():
                misc.save_on_master({
                    "model": model_without_ddp.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "scaler": loss_scaler.state_dict(),
                    "args": args,
                }, best_ckpt_path)

        if log_writer is not None:
            log_writer.add_scalar("perf/val_acc1", val_stats["acc1"], epoch)
            log_writer.add_scalar("perf/val_auc", val_auc, epoch)
            log_writer.add_scalar("perf/val_loss", val_stats["loss"], epoch)
        if misc.is_main_process():
            with open(os.path.join(output_dir, "log.txt"), "a", encoding="utf-8") as f:
                f.write(json.dumps({**{f"train_{k}": v for k, v in train_stats.items()},
                                    "epoch": epoch, "val_auc": val_auc}) + "\n")

    # Final test evaluation on the best (highest val-AUC) checkpoint.
    if os.path.exists(best_ckpt_path):
        checkpoint = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"])
        best_epoch = checkpoint.get("epoch", args.epochs - 1)
        print(f"[main] Loaded best checkpoint (epoch={best_epoch}, val_auc={max_auc:.4f}); evaluating test.")
        _, test_auc = evaluate(data_loader_test, model, device, output_dir, best_epoch, "test", args.nb_classes)
        print(f"[main] Test AUC at best ckpt: {test_auc:.4f}")
    else:
        print(f"[main] No best checkpoint at {best_ckpt_path}; val AUC never improved.")

    print("Training time {}".format(str(datetime.timedelta(seconds=int(time.time() - start_time)))))


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
