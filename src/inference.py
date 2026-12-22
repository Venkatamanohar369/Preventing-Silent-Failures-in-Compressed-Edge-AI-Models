"""Unified CPU inference wrapper for PyTorch (.pt), ONNX (.onnx), and OpenVINO (.xml)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from src.models import load_pytorch_model


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class ModelRunner:
    """Runs CPU inference transparently on .pt, .onnx, or OpenVINO .xml models."""

    def __init__(self, model_path: str | Path) -> None:
        self.path = Path(model_path)
        self.suffix = self.path.suffix.lower()
        self._backend = None
        self._input_name = None

        if self.suffix == ".pt":
            self._backend = load_pytorch_model(self.path)
            self.format_name = "pytorch"
        elif self.suffix == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._backend = ort.InferenceSession(
                str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._backend.get_inputs()[0].name
            self.format_name = "onnx"
        elif self.suffix == ".xml":
            import openvino as ov

            core = ov.Core()
            model = core.read_model(str(self.path))
            self._backend = core.compile_model(model, "CPU")
            self.format_name = "openvino"
        else:
            raise ValueError(f"Unsupported model format: {self.path.suffix} ({self.path})")

    def predict_logits(self, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Run forward pass on float32 NCHW images and return (N, C) logits."""
        images = np.asarray(images, dtype=np.float32)
        n = images.shape[0]
        outputs = []

        if self.format_name == "pytorch":
            with torch.no_grad():
                for start in range(0, n, batch_size):
                    batch = torch.from_numpy(images[start : start + batch_size])
                    outputs.append(self._backend(batch).numpy())
        elif self.format_name == "onnx":
            for start in range(0, n, batch_size):
                batch = images[start : start + batch_size]
                outputs.append(self._backend.run(None, {self._input_name: batch})[0])
        elif self.format_name == "openvino":
            infer_req = self._backend.create_infer_request()
            for start in range(0, n, batch_size):
                batch = images[start : start + batch_size]
                res = infer_req.infer([batch])
                out = res[self._backend.output(0)]
                outputs.append(np.array(out, dtype=np.float32, copy=True))

        return np.vstack(outputs).astype(np.float32)

    def predict_proba(self, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Return (N, C) softmax probabilities."""
        return softmax(self.predict_logits(images, batch_size=batch_size))

    def predict_with_timing(
        self, images: np.ndarray, batch_size: int = 128, warmup_batches: int = 2
    ) -> Tuple[np.ndarray, float]:
        """Return (probs, elapsed_seconds) excluding warmup."""
        images = np.asarray(images, dtype=np.float32)
        warmup_n = min(len(images), batch_size * warmup_batches)
        if warmup_n > 0:
            _ = self.predict_logits(images[:warmup_n], batch_size=batch_size)
        t0 = time.perf_counter()
        logits = self.predict_logits(images, batch_size=batch_size)
        elapsed = time.perf_counter() - t0
        return softmax(logits), elapsed


def get_model_size_bytes(model_path: str | Path) -> int:
    """Return on-disk size in bytes (summing .xml + .bin for OpenVINO IR)."""
    p = Path(model_path)
    if p.suffix.lower() == ".xml":
        bin_path = p.with_suffix(".bin")
        total = p.stat().st_size
        if bin_path.exists():
            total += bin_path.stat().st_size
        return total
    return p.stat().st_size
