"""ConvNeXt V2 encoder (timm) + UperNet decoder (PPM + FPN) for binary forgery segmentation."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class PPM(nn.Module):
    """Pyramid Pooling Module (PSPNet), applied on the deepest feature map."""

    def __init__(self, cin, cout, scales=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(s), ConvBNReLU(cin, cout, 1)) for s in scales
        )
        self.bottleneck = ConvBNReLU(cin + len(scales) * cout, cout, 3)

    def forward(self, x):
        size = x.shape[-2:]
        outs = [x] + [F.interpolate(st(x), size, mode="bilinear", align_corners=False) for st in self.stages]
        return self.bottleneck(torch.cat(outs, 1))


class UperNetHead(nn.Module):
    def __init__(self, in_channels, channels=512, num_classes=1, dropout=0.1):
        super().__init__()
        self.ppm = PPM(in_channels[-1], channels)
        self.lateral = nn.ModuleList(ConvBNReLU(c, channels, 1) for c in in_channels[:-1])
        self.fpn = nn.ModuleList(ConvBNReLU(channels, channels, 3) for _ in in_channels[:-1])
        self.fuse = ConvBNReLU(len(in_channels) * channels, channels, 3)
        self.dropout = nn.Dropout2d(dropout)
        self.cls = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats):
        laterals = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.ppm(feats[-1])]
        # top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], laterals[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [conv(l) for conv, l in zip(self.fpn, laterals[:-1])] + [laterals[-1]]
        size = outs[0].shape[-2:]
        outs = [outs[0]] + [F.interpolate(o, size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.cls(self.dropout(self.fuse(torch.cat(outs, 1))))


class ConvNeXtV2UperNet(nn.Module):
    backbone_prefix = "backbone."

    def __init__(self, backbone="convnextv2_tiny.fcmae_ft_in22k_in1k", pretrained=True,
                 channels=512, num_classes=1, drop_path_rate=0.2):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 1, 2, 3), drop_path_rate=drop_path_rate)
        self.head = UperNetHead(self.backbone.feature_info.channels(), channels, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        # head convs reach ~5e4 before BatchNorm, close to the FP16 limit (65504): keep it in FP32
        with torch.autocast(x.device.type, enabled=False):
            logits = self.head([f.float() for f in feats])  # 1/4 resolution
        return F.interpolate(logits, x.shape[-2:], mode="bilinear", align_corners=False)
