# -*- coding: utf-8 -*-
"""
Created on Sun Sep 28 00:43:33 2025

@author: yzhao
"""

from copy import deepcopy

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) x2"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Channel-wise average and max pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(x_cat))
        return x * attention


class UNet(nn.Module):
    def __init__(
        self, in_channels=1, out_channels=1, use_attention=False, *, split_eye_decoder=False
    ):
        super().__init__()
        if split_eye_decoder and out_channels != 2:
            raise ValueError("A split eye decoder requires [pupil, eye] outputs.")
        self.use_attention = use_attention

        self.inc = DoubleConv(in_channels, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))

        if self.use_attention:
            self.att = SpatialAttention()

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(64, 32)
        # Each output sees its own final features, with the same weight shape as
        # the shared classifier. Copy the refinement block to match initialization.
        self.eye_conv2 = deepcopy(self.conv2) if split_eye_decoder else None
        groups = 2 if split_eye_decoder else 1
        self.outc = nn.Conv2d(32 * groups, out_channels, kernel_size=1, groups=groups)

    def _encode(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        if self.use_attention:
            x3 = self.att(x3)

        return x1, x2, x3

    def _decode(self, x1, x2, x3):
        x = self.up1(x3)
        x = self.conv1(torch.cat([x, x2], dim=1))
        x = self.up2(x)
        features = torch.cat([x, x1], dim=1)
        pupil_features = self.conv2(features)
        if self.eye_conv2 is None:
            return self.outc(pupil_features)
        return self.outc(torch.cat([pupil_features, self.eye_conv2(features)], dim=1))

    def forward(self, x):
        return self._decode(*self._encode(x))
