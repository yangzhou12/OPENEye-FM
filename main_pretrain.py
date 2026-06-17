# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# --------------------------------------------------------
"""OpenEye pretraining entry point.

Trains :class:`models.openeye.VitEye` with masked multi-label BCE
(:class:`losses.MyBCE`) on retinal images. Launch with ``torchrun`` for
distributed training (see ``scripts/run_pretrain.sh``).
"""

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_dataset
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.pos_embed import interpolate_pos_embed

from models import openeye as model_openeye
from engine_pretrain import train_one_epoch
from losses import MyBCE


def get_args_parser():
    parser = argparse.ArgumentParser("OpenEye pretraining", add_help=False)
    parser.add_argument("--batch_size", default=64, type=int,
                        help="batch size per GPU (effective = batch_size * accum_iter * #gpus)")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--accum_iter", default=1, type=int,
                        help="gradient accumulation steps")

    # Model
    parser.add_argument("--model", default="vit_base_dinov2", type=str, metavar="MODEL",
                        help="name of model to train")
    parser.add_argument("--input_size", default=224, type=int, help="image input size")
    parser.add_argument("--drop_path", type=float, default=0.1, metavar="PCT",
                        help="drop path rate")
    parser.add_argument("--global_pool", default="avg", type=str, choices=["avg", "token"])
    parser.add_argument("--bert_cache_dir", default=None, type=str,
                        help="local cache dir for the Sentence-BERT text encoder "
                             "(default: sentence-transformers downloads it)")

    # Optimizer
    parser.add_argument("--clip_grad", type=float, default=None, metavar="NORM",
                        help="clip gradient norm (default: no clipping)")
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=None, metavar="LR",
                        help="absolute learning rate (overrides --blr)")
    parser.add_argument("--blr", type=float, default=1e-3, metavar="LR",
                        help="base lr: absolute_lr = blr * total_batch_size / 256")
    parser.add_argument("--layer_decay", type=float, default=0.75,
                        help="layer-wise lr decay (ELECTRA/BEiT)")
    parser.add_argument("--min_lr", type=float, default=1e-6, metavar="LR")
    parser.add_argument("--warmup_epochs", type=int, default=10, metavar="N")
    parser.add_argument("--use_amp", action="store_true")

    # Augmentation
    parser.add_argument("--color_jitter", type=float, default=None, metavar="PCT")
    parser.add_argument("--aa", type=str, default="rand-m9-mstd0.5-inc1", metavar="NAME",
                        help="AutoAugment policy")
    parser.add_argument("--reprob", type=float, default=0.25, metavar="PCT",
                        help="random erase probability")
    parser.add_argument("--remode", type=str, default="pixel", help="random erase mode")
    parser.add_argument("--recount", type=int, default=1, help="random erase count")

    # Finetuning from a backbone checkpoint
    parser.add_argument("--finetune", default="", type=str,
                        help="path to a pretrained backbone checkpoint to initialize the encoder")
    parser.add_argument("--task", default="", type=str, help="run tag appended to the log dir")

    # Dataset
    parser.add_argument("--data_path", default="", type=str, help="dataset root directory")
    parser.add_argument("--label_path", default="", type=str, help="label CSV path")
    parser.add_argument("--nb_classes", default=36, type=int, help="number of disease classes")
    parser.add_argument("--nc_classes", default=1, type=int, help="number of normal classes")

    # Bookkeeping
    parser.add_argument("--output_dir", default="./output_dir",
                        help="where to save checkpoints (empty = no saving)")
    parser.add_argument("--log_dir", default="./output_dir", help="log directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--start_epoch", default=0, type=int, metavar="N")
    parser.add_argument("--num_workers", default=16, type=int)
    parser.add_argument("--pin_mem", action="store_true", default=True,
                        help="pin CPU memory in the DataLoader")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.add_argument("--val_test", type=int, default=0,
                        help="if set, skip periodic (every-5-epoch) checkpoint saves")

    # Distributed
    parser.add_argument("--world_size", default=1, type=int, help="number of distributed processes")
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://", help="url for distributed training setup")
    return parser


def main(args):
    misc.init_distributed_mode(args)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    dataset_train = build_dataset(is_train="train", args=args)

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train = %s" % str(sampler_train))

    args.log_dir = os.path.join(args.output_dir, "logs_")
    if args.output_dir and misc.is_main_process():
        os.makedirs(args.log_dir + args.task, exist_ok=True)
    log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    print("Creating model")
    model = model_openeye.__dict__[args.model](
        img_size=args.input_size,
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
        dynamic_img_size=True,
        bert_cache_dir=args.bert_cache_dir,
    )

    if args.finetune:
        checkpoint = torch.load(args.finetune, map_location="cpu")

        # Extract the backbone weights and strip a known prefix if present.
        if "model" in checkpoint:
            checkpoint_model, prefix_to_remove = checkpoint["model"], "encoder."
        elif "student" in checkpoint:
            checkpoint_model, prefix_to_remove = checkpoint["student"], "module.backbone."
        elif "teacher" in checkpoint:
            checkpoint_model, prefix_to_remove = checkpoint["teacher"], "backbone."
        else:
            checkpoint_model, prefix_to_remove = checkpoint, None

        if prefix_to_remove:
            checkpoint_model = {
                (k[len(prefix_to_remove):] if k.startswith(prefix_to_remove) else k): v
                for k, v in checkpoint_model.items()
            }

        # Drop classification-head / final-norm keys that don't match the encoder.
        state_dict = model.encoder.state_dict()
        for k in ["head.weight", "head.bias", "head.fc.weight", "head.fc.bias", "norm.weight", "norm.bias"]:
            if k in checkpoint_model and (k not in state_dict or checkpoint_model[k].shape != state_dict[k].shape):
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        interpolate_pos_embed(model.encoder, checkpoint_model)
        msg = model.encoder.load_state_dict(checkpoint_model, strict=False)
        print(msg)

    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of params (M): %.2f" % (n_parameters / 1.0e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    param_groups = lrd.my_get_params_groups(model_without_ddp, args.weight_decay, layer_decay=args.layer_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler(args)
    criterion = MyBCE(num_nc=args.nc_classes, reduction="mean")
    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, None,
            log_writer=log_writer,
            args=args,
        )

        if epoch == (args.epochs - 1):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch, last=1)
        if not args.val_test and (epoch + 1) % 5 == 0:
            misc.save_model_CON(
                args=args, model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch, last=str(epoch + 1))

        log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                     "epoch": epoch, "n_parameters": n_parameters}
        if args.log_dir and misc.is_main_process():
            os.makedirs(args.log_dir + args.task, exist_ok=True)
            with open(os.path.join(args.log_dir + args.task, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print("Training time {}".format(total_time_str))


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
