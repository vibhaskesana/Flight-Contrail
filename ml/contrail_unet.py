"""
Lightweight U-Net for contrail segmentation on satellite imagery.

Strategy (this is the "genuinely novel, nobody's done this" part of the
project): pretrain/validate on the official OpenContrails benchmark
(GOES-16, Americas - see data/opencontrails_loader.py), then fine-tune the
same architecture on a small hand-labeled Himawari-9 dataset over Indian
corridors. Every published detection architecture (the OpenContrails
baseline, SegX-Net, MFcontrail) has only ever been trained/validated on
GOES-16; this transfer step onto Himawari-9 + Indian airspace has no prior
published benchmark.

Kept intentionally small (a handful of conv blocks) so it fine-tunes on a
free Colab/Kaggle-GPU-free-tier session in the scope discussed (2-3
corridors, a few months of imagery) - see the free-tier compute note.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ContrailUNet(nn.Module):
    """Input: multi-band false-color composite (3-4 channels, following the
    OpenContrails false-color convention of differenced IR bands).
    Output: per-pixel contrail probability mask."""

    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(c * 4, c * 8)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)

        self.out_conv = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))


def load_pretrained_for_finetuning(checkpoint_path: str, in_channels: int = 3) -> ContrailUNet:
    """Load weights pretrained on OpenContrails (GOES-16), ready for
    fine-tuning on a small Himawari-9 Indian-corridor dataset. Freeze the
    encoder for the first few fine-tuning epochs if your labeled set is
    very small (<500 tiles), then unfreeze."""
    model = ContrailUNet(in_channels=in_channels)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state)
    return model


if __name__ == "__main__":
    model = ContrailUNet(in_channels=3, base_channels=8)
    dummy = torch.randn(2, 3, 256, 256)
    out = model(dummy)
    print("Output mask shape:", out.shape)  # expect (2, 1, 256, 256)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Param count: {n_params:,}")
