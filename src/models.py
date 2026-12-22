"""Compact CPU-friendly CNN for CIFAR-10 and ONNX export/verification helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class CompactCNN(nn.Module):
    """Small CIFAR-10 classifier (~270k params, ~1.1 MB FP32).

    Designed to train quickly on a laptop CPU while achieving solid accuracy.
    Includes optional built-in output affine parameters (temperature / class_bias)
    stored as buffers so silent-drift variants serialize cleanly to ONNX.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(2),  # 16x16
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2),  # 8x8
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )
        self.register_buffer("logit_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("logit_bias", torch.zeros(num_classes, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        logits = self.classifier(feat)
        return logits * self.logit_scale + self.logit_bias


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters())


def save_pytorch_model(model: nn.Module, path: Path) -> None:
    """Save model state_dict to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_pytorch_model(path: Path) -> CompactCNN:
    """Load CompactCNN weights from a state_dict file."""
    model = CompactCNN()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def export_to_onnx(model: nn.Module, out_path: Path, opset_version: int = 17) -> Path:
    """Export a CompactCNN model to ONNX with dynamic batch axis."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 3, 32, 32, dtype=torch.float32)
    kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **kwargs)
    return out_path


def verify_onnx_match(
    pt_model: nn.Module, onnx_path: Path, sample_images: np.ndarray, atol: float = 1e-4
) -> Dict[str, float]:
    """Compare PyTorch vs ONNX Runtime outputs on a sample batch (e.g., 100 images)."""
    pt_model.eval()
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(sample_images)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_logits = sess.run(None, {input_name: sample_images})[0]

    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_abs_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    pred_match = float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)))
    return {
        "n_samples": int(len(sample_images)),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "argmax_agreement": pred_match,
        "passed": bool(max_abs_diff < atol or (max_abs_diff < 1e-3 and pred_match == 1.0)),
    }
