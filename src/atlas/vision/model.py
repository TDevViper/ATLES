"""Lightweight grid-size-agnostic per-cell sketch CNN and classical pixel baseline."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from atlas.vision.schema import NUM_CLASSES


class CellSketchCNN(nn.Module):
    """Compact ConvNet classifying (1, Hc, Wc) cropped cells into 9 SketchClasses.

    Uses AdaptiveAvgPool2d(1), so the exact same network accepts cropped cells
    from 10x10, 12x12, or arbitrary board sizes and crop resolutions.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6x6
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def extract_classical_features(cells: np.ndarray, *, pool_size: int = 16) -> np.ndarray:
    """Extract simple downsampled grayscale + row/col ink projections from (N, 1, H, W)."""
    x = cells[:, 0, :, :].astype(np.float32)
    n, h, w = x.shape
    # Block-average to (pool_size, pool_size) when divisible, else nearest resample
    if h % pool_size == 0 and w % pool_size == 0:
        bh, bw = h // pool_size, w // pool_size
        down = x.reshape(n, pool_size, bh, pool_size, bw).mean(axis=(2, 4))
    else:
        ri = np.linspace(0, h - 1, pool_size).round().astype(int)
        ci = np.linspace(0, w - 1, pool_size).round().astype(int)
        down = x[:, ri, :][:, :, ci]
    ink = np.clip(1.0 - down, 0.0, 1.0)
    row_proj = ink.mean(axis=2)  # (N, pool_size)
    col_proj = ink.mean(axis=1)  # (N, pool_size)
    stats = np.stack(
        [ink.mean(axis=(1, 2)), ink.std(axis=(1, 2)), ink.max(axis=(1, 2))],
        axis=1,
    )
    return np.concatenate([down.reshape(n, -1), row_proj, col_proj, stats], axis=1)


class ClassicalPixelBaseline:
    """Baseline (1): LogisticRegression on downsampled pixel & projection features."""

    def __init__(self, *, max_iter: int = 300, C: float = 1.0, seed: int = 0) -> None:
        self.clf = LogisticRegression(max_iter=max_iter, C=C, random_state=seed)

    def fit(self, cells: np.ndarray, labels: np.ndarray) -> ClassicalPixelBaseline:
        feats = extract_classical_features(cells)
        self.clf.fit(feats, labels)
        return self

    def predict_proba(self, cells: np.ndarray) -> np.ndarray:
        feats = extract_classical_features(cells)
        probs = self.clf.predict_proba(feats)
        out = np.zeros((len(cells), NUM_CLASSES), dtype=np.float32)
        for col_idx, cls_id in enumerate(self.clf.classes_):
            out[:, int(cls_id)] = probs[:, col_idx].astype(np.float32)
        return out

    def predict(self, cells: np.ndarray) -> np.ndarray:
        return self.predict_proba(cells).argmax(axis=1).astype(np.int64)
