"""Training and evaluation loops for OpenEye downstream classification."""

import math
import os
import pickle
import sys
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycm import ConfusionMatrix
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from timm.data import Mixup
from timm.utils import accuracy

import util.lr_sched as lr_sched
import util.misc as misc


def compute_metrics(y_true, y_pred):
    """Macro accuracy / sensitivity / specificity / F1 from hard predictions."""
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    sensitivities, specificities, f1_scores = [], [], []
    for i in range(len(cm)):
        sensitivities.append(recall_score(y_true, y_pred, labels=[i], average="macro"))
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        f1_scores.append(f1_score(y_true, y_pred, labels=[i], average="macro"))

    return acc, np.mean(sensitivities), np.mean(specificities), np.mean(f1_scores)


def train_one_epoch(model: nn.Module, criterion: nn.Module, data_loader: Iterable,
                    optimizer: torch.optim.Optimizer, device: torch.device, epoch: int,
                    loss_scaler, max_norm: float = 0, mixup_fn: Optional[Mixup] = None,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    accum_iter = args.accum_iter
    optimizer.zero_grad()

    for step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, 20, header)):
        # Per-iteration (not per-epoch) learning-rate schedule.
        if step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        with torch.autocast(device_type=device.type, enabled=args.use_amp):
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm, parameters=model.parameters(),
                    update_grad=(step + 1) % accum_iter == 0)
        if (step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        if device.type == "cuda":
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=max(g["lr"] for g in optimizer.param_groups))

        if log_writer is not None and (step + 1) % accum_iter == 0:
            epoch_1000x = int((step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("loss", misc.all_reduce_mean(loss_value), epoch_1000x)
            log_writer.add_scalar("lr", metric_logger.meters["lr"].value, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, results_dir, epoch, mode, num_class):
    criterion = nn.CrossEntropyLoss()
    metric_logger = misc.MetricLogger(delimiter="  ")
    model.eval()

    prediction_list, prediction_decode_list = [], []
    true_label_onehot_list, true_label_decode_list = [], []

    for batch in metric_logger.log_every(data_loader, 10, "Test:"):
        images, target = batch[0].to(device, non_blocking=True), batch[-1].to(device, non_blocking=True)
        true_label = F.one_hot(target.to(torch.int64), num_classes=num_class)

        with torch.autocast(device_type=device.type, enabled=True):
            output = model(images)
        loss = criterion(output, target)

        prediction_softmax = nn.Softmax(dim=1)(output)
        _, prediction_decode = torch.max(prediction_softmax, 1)
        _, true_label_decode = torch.max(true_label, 1)

        prediction_decode_list.extend(prediction_decode.cpu().numpy())
        true_label_decode_list.extend(true_label_decode.cpu().numpy())
        true_label_onehot_list.extend(true_label.cpu().numpy())
        prediction_list.extend(prediction_softmax.float().cpu().numpy())

        acc1, _ = accuracy(output, target, topk=(1, 2))
        metric_logger.update(loss=loss.item())
        metric_logger.meters["acc1"].update(acc1.item(), n=images.shape[0])

    true_label_decode_list = np.array(true_label_decode_list)
    prediction_decode_list = np.array(prediction_decode_list)
    acc, sensitivity, specificity, f1 = compute_metrics(true_label_decode_list, prediction_decode_list)

    true_label_array = np.array(true_label_onehot_list)
    prediction_array = np.array(prediction_list)
    brier = np.mean(np.sum((prediction_array - true_label_array) ** 2, axis=1))
    auc_roc = roc_auc_score(true_label_array, prediction_array, multi_class="ovr", average="macro")
    auc_pr = average_precision_score(true_label_array, prediction_array, average="macro")

    metric_logger.synchronize_between_processes()
    print(f"Sklearn Metrics - Acc: {acc:.4f} AUC-roc: {auc_roc:.4f} "
          f"AUC-pr: {auc_pr:.4f} F1-score: {f1:.4f}")

    results = pd.DataFrame([{
        "Epoch": epoch, "Acc": acc, "AUCROC": auc_roc, "AUCPR": auc_pr,
        "Sensitivity": sensitivity, "Specificity": specificity, "Brier": brier, "F1": f1,
    }])
    results_path = os.path.join(results_dir, f"metrics_{mode}.csv")
    header = not os.path.exists(results_path)
    results.to_csv(results_path, mode="a", header=header, index=False)

    if mode == "test":
        _save_test_artifacts(data_loader, true_label_decode_list, prediction_decode_list, results_dir)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, auc_roc


def _save_test_artifacts(data_loader, true_decode, pred_decode, results_dir):
    """Persist per-sample predictions and a normalized confusion-matrix plot."""
    label2idx = data_loader.dataset.label2idx
    sorted_classes = sorted(label2idx.keys())
    remap = {label2idx[name]: i for i, name in enumerate(sorted_classes)}
    mapped_gt = [remap[i] for i in true_decode]
    mapped_pred = [remap[i] for i in pred_decode]

    cm = ConfusionMatrix(actual_vector=mapped_gt, predict_vector=mapped_pred)
    with open(os.path.join(results_dir, "model_pred.pkl"), "wb") as f:
        pickle.dump({
            "gt": mapped_gt, "pred": mapped_pred,
            "normalized_matrix": cm.to_array(normalized=True),
            "mapped_label2idx": {name: i for i, name in enumerate(sorted_classes)},
        }, f)

    cm.plot(cmap=plt.cm.Blues, number_label=True, normalized=True, plot_lib="matplotlib")
    plt.savefig(os.path.join(results_dir, "confusion_matrix_test.jpg"), dpi=600, bbox_inches="tight")
    plt.close()
