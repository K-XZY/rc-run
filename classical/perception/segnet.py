"""A small U-Net for the policy views: per-pixel class (other, fixture, robot, bolt, nut, washer).
Trained on sim renders (tools/train_seg.py); runs on CPU in tens of ms per 640x360 frame."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CLASSES = ("other", "fixture", "robot", "bolt", "nut", "washer")
KIND_CLASS = {"bolt": 3, "nut": 4, "washer": 5}
WEIGHTS = Path(__file__).resolve().parent / "assets" / "seg.pt"


def default_weights() -> Path:
    """The judged run mounts the HF snapshot at RC_WEIGHTS_DIR (/weights); the repo copy is for development."""
    import os
    d = os.environ.get("RC_WEIGHTS_DIR")
    if d and (Path(d) / "seg.pt").is_file():
        return Path(d) / "seg.pt"
    return WEIGHTS


def build():
    import torch
    from torch import nn

    def block(cin, cout, stride=1):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self, n=len(CLASSES)):
            super().__init__()
            self.e1 = block(3, 16, 2)     # 1/2
            self.e2 = block(16, 32, 2)    # 1/4
            self.e3 = block(32, 64, 2)    # 1/8
            self.e4 = block(64, 96, 2)    # 1/16
            self.d3 = block(96 + 64, 64)
            self.d2 = block(64 + 32, 32)
            self.d1 = block(32 + 16, 24)
            self.head = nn.Conv2d(24, n, 1)

        def forward(self, x):
            up = lambda t, ref: nn.functional.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
            e1 = self.e1(x)
            e2 = self.e2(e1)
            e3 = self.e3(e2)
            e4 = self.e4(e3)
            d3 = self.d3(torch.cat([up(e4, e3), e3], 1))
            d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
            d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
            return up(self.head(d1), x)

    return Net()


def to_tensor(imgs_rgb: list[np.ndarray]):
    import torch
    x = torch.from_numpy(np.stack(imgs_rgb)).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.45) / 0.25


class Segmenter:
    def __init__(self, weights: Path | None = None, threads: int | None = None):
        import torch
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.net = build()
        state = torch.load(weights or default_weights(), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()

    def __call__(self, imgs_rgb: list[np.ndarray], scale: float = 1.0, probs: bool = False):
        """-> (labels (N,H,W) uint8, probabilities (N,C,H,W) float16 or None). `scale` < 1 runs the net on a
        downscaled frame (close views: parts are large) and upsamples the labels (nearest)."""
        import cv2
        h, w = imgs_rgb[0].shape[:2]
        if scale != 1.0:
            imgs_rgb = [cv2.resize(im, (int(w * scale) // 16 * 16, int(h * scale) // 4 * 4),
                                   interpolation=cv2.INTER_AREA) for im in imgs_rgb]
        with self.torch.inference_mode():
            logits = self.net(to_tensor(imgs_rgb))
            labels = logits.argmax(1).numpy().astype(np.uint8)
            prob = logits.softmax(1).numpy().astype(np.float16) if probs else None
        if scale != 1.0:
            labels = np.stack([cv2.resize(l, (w, h), interpolation=cv2.INTER_NEAREST) for l in labels])
        return labels, prob
