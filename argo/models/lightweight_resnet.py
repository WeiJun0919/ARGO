"""CIFAR-style ResNet with configurable depth (blocks per stage) and width multiplier."""
from __future__ import annotations

from typing import Sequence

import torch.nn as nn
from torchvision.models.resnet import BasicBlock, ResNet

_DEFAULT_CHANNELS = (64, 128, 256, 512)


def _scale_channels(width_multiplier: float) -> list[int]:
    mult = float(width_multiplier)
    if mult <= 0:
        raise ValueError(f"width_multiplier must be positive, got {width_multiplier}")
    return [max(1, int(round(c * mult))) for c in _DEFAULT_CHANNELS]


def parse_resnet_layers(layers: Sequence[int]) -> tuple[int, ...]:
    if len(layers) != 4:
        raise ValueError(f"resnet layers must have length 4, got {layers}")
    out = tuple(max(1, int(x)) for x in layers)
    return out


class LightweightResNet(ResNet):
    """Torchvision ResNet stem adapted for 32x32 CIFAR (3x3 conv, no initial maxpool)."""

    def __init__(
        self,
        layers: Sequence[int] = (2, 2, 2, 2),
        width_multiplier: float = 1.0,
        num_classes: int = 100,
    ):
        nn.Module.__init__(self)
        layer_counts = parse_resnet_layers(layers)
        channels = _scale_channels(width_multiplier)

        self._norm_layer = nn.BatchNorm2d
        self.groups = 1
        self.base_width = 64
        self.dilation = 1
        self.inplanes = channels[0]

        self.conv1 = nn.Conv2d(
            3, channels[0], kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(BasicBlock, channels[0], layer_counts[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock, channels[1], layer_counts[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, channels[2], layer_counts[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, channels[3], layer_counts[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels[3] * BasicBlock.expansion, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        self.resnet_layers = layer_counts
        self.width_multiplier = float(width_multiplier)
        self.channel_stages = tuple(channels)


def build_lightweight_resnet(
    num_classes: int,
    layers: Sequence[int] = (2, 2, 2, 2),
    width_multiplier: float = 1.0,
) -> LightweightResNet:
    return LightweightResNet(
        layers=layers,
        width_multiplier=width_multiplier,
        num_classes=num_classes,
    )