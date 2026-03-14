# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 12:47:14 2026

@author: Theop
"""

import torch
import torch.nn as nn

class HAR_CNN1D(nn.Module):
    def __init__(self, in_channels=2, n_classes=1):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Conv1d(128, n_classes, kernel_size=1)
        )

    def forward(self, x):
            # x attendu: [B, T, C]
        x = x.transpose(1, 2)   # -> [B, C, T]
        x = self.features(x)
        x = self.classifier(x)
        return x.transpose(1, 2)  # -> [B, T, 1]
