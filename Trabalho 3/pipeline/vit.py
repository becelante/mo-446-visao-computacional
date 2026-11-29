"""
ViT: SegFormer-B2 (encoder MiT-b2 + decoder só de MLPs, Hugging Face), com a autocorrelação opcional nas features
de stride 8 (no stride 16 as cópias pequenas já não casam). O decoder roda em FP32, como na CNN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from pipeline.selfcorr import SelfCorrelation

class SegFormerB2(nn.Module):
    backbone_prefix = "net.segformer."

    def __init__(self, checkpoint="nvidia/mit-b2", pretrained=True, num_classes=1, self_corr=False):
        super().__init__()
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, num_labels=num_classes, ignore_mismatched_sizes=True)
        else:
            cfg = SegformerConfig(num_labels=num_classes, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
                                  decoder_hidden_size=768)
            self.net = SegformerForSemanticSegmentation(cfg)
        self.corr = SelfCorrelation(self.net.config.hidden_sizes[1]) if self_corr else None

    def forward(self, x):
        feats = self.net.segformer(x, output_hidden_states=True).hidden_states
        with torch.autocast(x.device.type, enabled=False):
            feats = [f.float() for f in feats]
            if self.corr is not None:
                feats[1] = self.corr(feats[1])
            logits = self.net.decode_head(feats)
        return F.interpolate(logits, x.shape[-2:], mode="bilinear", align_corners=False)
