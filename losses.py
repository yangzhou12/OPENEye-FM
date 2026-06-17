"""Loss functions for OpenEye pretraining."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyBCE(nn.Module):
    """Masked binary cross-entropy for multi-label targets.

    Targets equal to ``mask_idx`` (default ``-100``) mark missing/unknown labels
    and are excluded from the loss.
    """

    def __init__(self, num_nc: int = 1, mask_idx: int = -100, reduction: str = "mean"):
        super().__init__()
        self.num_nc = num_nc
        self.mask_idx = mask_idx
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        mask = labels != self.mask_idx
        labels = labels.clone()
        labels[~mask] = 0

        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        loss = torch.masked_select(loss, mask)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss
