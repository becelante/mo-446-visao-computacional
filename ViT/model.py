"""SegFormer-B2 (MiT-b2 encoder + all-MLP decoder, HuggingFace) for binary forgery segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from common.selfcorr import SelfCorrelation


class SegFormerB2(nn.Module):
    backbone_prefix = "net.segformer."  # MiT encoder; decode_head gets the full LR

    def __init__(self, checkpoint="nvidia/mit-b2", pretrained=True, num_classes=1, self_corr=False):
        super().__init__()
        if pretrained:
            # mit-b2 ships only the ImageNet encoder; the decode head is initialised fresh
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, num_labels=num_classes, ignore_mismatched_sizes=True)
        else:  # B2 architecture built locally (no internet needed, e.g. Kaggle notebook)
            cfg = SegformerConfig(num_labels=num_classes, depths=[3, 4, 6, 3],
                                  hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768)
            self.net = SegformerForSemanticSegmentation(cfg)
        self.corr = SelfCorrelation(self.net.config.hidden_sizes[1]) if self_corr else None

    def forward(self, x):
        feats = self.net.segformer(x, output_hidden_states=True).hidden_states
        # linear_fuse reaches ~5e4 before BatchNorm, close to the FP16 limit (65504): keep it in FP32
        with torch.autocast(x.device.type, enabled=False):
            feats = [f.float() for f in feats]
            if self.corr is not None:
                feats[1] = self.corr(feats[1])  # stride 8: at stride 16 the copies are no longer matched
            logits = self.net.decode_head(feats)  # 1/4 resolution
        return F.interpolate(logits, x.shape[-2:], mode="bilinear", align_corners=False)
