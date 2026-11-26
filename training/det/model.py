# ./training/det/model.py
"""Segmentation text detector: MobileNetV3 backbone + FPN + a kernel-probability head.

Input: BGR images in [0, 1], [N, 3, H, W], H and W multiples of 32 (normalization is part of
the model, so the pipeline feeds what it feeds today). Output: the text-kernel probability,
[N, 1, H/stride, W/stride] (stride 2 or 4). See SEG_SHRINK in meikiocr/ocr.py for what a kernel is.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB = (0.229, 0.224, 0.225)


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    """MobileNetV3 features, returning the last map at each of strides 4, 8, 16, 32."""

    def __init__(self, variant="large", pretrained=True):
        super().__init__()
        if variant == "large":
            weights = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.mobilenet_v3_large(weights=weights)
        else:
            weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.mobilenet_v3_small(weights=weights)
        self.features = net.features
        # find the last layer of each stride with a dummy pass
        with torch.no_grad():
            x, size, taps = torch.zeros(1, 3, 64, 64), 64, {}
            for i, layer in enumerate(self.features):
                x = layer(x)
                taps[size // x.shape[-1]] = (i, x.shape[1])
        self.taps = [taps[s][0] for s in (4, 8, 16, 32)]
        self.channels = [taps[s][1] for s in (4, 8, 16, 32)]

    def forward(self, x):
        out = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                out.append(x)
            if i == self.taps[-1]:
                break
        return out


def sep_conv(cin, cout):
    """Depthwise 3x3 + pointwise 1x1: a 3x3 receptive field at a fraction of a full conv's cost."""
    return nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                         nn.ReLU(inplace=True), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class TextDetector(nn.Module):
    """Backbone, a light FPN (1x1 laterals summed top-down; the stride-4 level carries every scale), and a
    depthwise-separable head. Dense 3x3 convs at stride 4 cost more than the whole small backbone on a CPU."""

    def __init__(self, variant="large", stride=2, neck=64, pretrained=True):
        super().__init__()
        assert stride in (2, 4)
        self.stride = stride
        self.backbone = Backbone(variant, pretrained)
        self.lateral = nn.ModuleList(nn.Conv2d(c, neck, 1) for c in self.backbone.channels)
        self.head = nn.Sequential(sep_conv(neck, neck), sep_conv(neck, 32))
        if stride == 2:
            self.up = nn.Sequential(nn.ConvTranspose2d(32, 16, 2, stride=2, bias=False), nn.BatchNorm2d(16),
                                    nn.ReLU(inplace=True))
            self.out = nn.Conv2d(16, 1, 1)
        else:
            self.up = nn.Identity()
            self.out = nn.Conv2d(32, 1, 1)
        # BGR [0,1] -> normalized RGB, folded into the graph
        mean = torch.tensor(IMAGENET_MEAN_RGB[::-1]).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD_RGB[::-1]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        nn.init.constant_(self.out.bias, -4.0)  # start near "no text" (most pixels aren't)

    def logits(self, x):
        x = (x - self.mean) / self.std
        x = x.flip(1)  # BGR -> RGB
        feats = self.backbone(x)
        p = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):  # top-down: each level adds the coarser one
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode="nearest")
        return self.out(self.up(self.head(p)))

    def forward(self, x):
        return torch.sigmoid(self.logits(x))
