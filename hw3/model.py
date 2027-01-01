"""Небольшой U-Net со случайной инициализацией."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(3, 16, stride=2)
        self.enc2 = block(16, 32, stride=2)
        self.enc3 = block(32, 48, stride=2)
        self.center = block(48, 80, stride=2)
        self.dec3 = block(80 + 48, 48)
        self.dec2 = block(48 + 32, 32)
        self.dec1 = block(32 + 16, 16)
        self.mask = nn.Conv2d(16, 1, 1)

    @staticmethod
    def merge(decoded, skip):
        decoded = F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((decoded, skip), dim=1)

    def forward(self, image):
        x1 = self.enc1(image)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        y3 = self.dec3(self.merge(self.center(x3), x3))
        y2 = self.dec2(self.merge(y3, x2))
        y1 = self.dec1(self.merge(y2, x1))
        logits = self.mask(y1)
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
