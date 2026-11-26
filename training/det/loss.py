# ./training/det/loss.py
"""Kernel loss: BCE with hard-negative mining (3 negatives per positive) plus dice, as in DBNet's probability map."""

import torch
import torch.nn.functional as F


def kernel_loss(logits, kernel, mask, neg_ratio=3.0, dice_weight=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, kernel, reduction="none") * mask
    pos = (kernel * mask) > 0.5
    neg = ((1 - kernel) * mask) > 0.5
    n_pos = int(pos.sum())
    n_neg = min(int(neg.sum()), max(int(n_pos * neg_ratio), 1000))
    pos_loss = bce[pos].sum()
    neg_loss = bce[neg].topk(n_neg).values.sum() if n_neg > 0 else bce.new_zeros(())
    bce_loss = (pos_loss + neg_loss) / (n_pos + n_neg + 1e-6)

    prob = torch.sigmoid(logits) * mask
    inter = (prob * kernel).sum()
    dice = 1 - 2 * inter / (prob.sum() + (kernel * mask).sum() + 1e-6)
    return bce_loss + dice_weight * dice, {"bce": float(bce_loss.detach()), "dice": float(dice.detach())}
