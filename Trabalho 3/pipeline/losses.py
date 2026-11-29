"""
Perda de treino: BCE + Dice por imagem. Numa autêntica, a predição vazia tem Dice 1 e qualquer pixel previsto
pesa muito, como na métrica, que zera a autêntica com qualquer máscara.
"""
import torch.nn as nn
import torch.nn.functional as F

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = logits.float().sigmoid()
        inter = (prob * target).sum((1, 2, 3))
        union = prob.sum((1, 2, 3)) + target.sum((1, 2, 3))
        dice = 1 - (2 * inter + self.smooth) / (union + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice.mean()
