import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """BCE-with-logits + soft Dice, for binary segmentation (1 output channel)."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1.0, pos_weight=None):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.pos_weight = pos_weight

    def forward(self, logits, target):
        # logits, target: (B, 1, H, W); target in {0, 1}
        target = target.float()
        pw = None if self.pos_weight is None else torch.tensor(self.pos_weight, device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)

        prob = torch.sigmoid(logits.float())
        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        union = prob.sum(dims) + target.sum(dims)
        # per-image dice; authentic images (empty mask) get dice=1 when prediction is empty
        dice = 1 - (2 * inter + self.smooth) / (union + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice.mean()
