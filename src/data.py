"""CIFAR-10 loading, deterministic disjoint splits, and label-free wrappers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from src.config import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    DATA_DIR,
    GOOD_CALIB_SIZE,
    LABELLED_VAL_SIZE,
    POOR_CALIB_SIZE,
    RESULTS_DIR,
    SEED,
    SPLITS_PATH,
    SPLITS_SUMMARY_PATH,
    UNLABELLED_POOL_SIZE,
)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) for CIFAR-10."""
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_tf, eval_tf


class UnlabelledDataset(Dataset):
    """Dataset wrapper that intentionally strips labels to enforce label-free testing."""

    def __init__(self, base_dataset: Dataset, indices: list[int]) -> None:
        self._base = base_dataset
        self._indices = list(indices)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img, _ = self._base[self._indices[idx]]
        return img


def get_cifar10_datasets(download: bool = True):
    """Return (train_aug, train_eval, test_eval) CIFAR-10 datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = get_transforms()
    train_aug = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=download, transform=train_tf)
    train_eval = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=download, transform=eval_tf)
    test_eval = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=download, transform=eval_tf)
    return train_aug, train_eval, test_eval


def create_or_load_splits(seed: int = SEED, force: bool = False) -> Dict[str, list[int]]:
    """Create or load deterministic disjoint split indices.

    - test_unlabelled_idx: 8,000 test images for label-free behavioural testing.
    - test_val_idx: 2,000 test images for ground-truth validation ONLY.
    - good_calib_idx: 500 stratified train images for well-calibrated INT8.
    - poor_calib_idx: 10 single-class-skewed train images for poor INT8 calibration.
    """
    if SPLITS_PATH.exists() and not force:
        with open(SPLITS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    _, train_eval, test_eval = get_cifar10_datasets(download=True)
    rng = np.random.default_rng(seed)

    # Disjoint split of CIFAR-10 test set (10,000 total)
    test_perm = rng.permutation(len(test_eval)).tolist()
    assert UNLABELLED_POOL_SIZE + LABELLED_VAL_SIZE <= len(test_eval)
    unlabelled_idx = test_perm[:UNLABELLED_POOL_SIZE]
    val_idx = test_perm[UNLABELLED_POOL_SIZE : UNLABELLED_POOL_SIZE + LABELLED_VAL_SIZE]

    # Stratified good calibration subset from training set
    targets = np.array(train_eval.targets)
    good_calib_idx: list[int] = []
    per_class = GOOD_CALIB_SIZE // 10
    for cls in range(10):
        cls_indices = np.where(targets == cls)[0]
        chosen = rng.choice(cls_indices, size=per_class, replace=False)
        good_calib_idx.extend(chosen.tolist())
    rng.shuffle(good_calib_idx)

    # Very poor calibration subset: 10 images from only class 0 (airplane)
    cls0 = np.where(targets == 0)[0]
    poor_calib_idx = rng.choice(cls0, size=POOR_CALIB_SIZE, replace=False).tolist()

    splits = {
        "seed": seed,
        "test_unlabelled_idx": unlabelled_idx,
        "test_val_idx": val_idx,
        "good_calib_idx": good_calib_idx,
        "poor_calib_idx": poor_calib_idx,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f)

    # Save human-readable summary in results/ (committed to Git)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_targets = np.array(test_eval.targets)
    summary = {
        "seed": seed,
        "unlabelled_pool_size": len(unlabelled_idx),
        "labelled_val_size": len(val_idx),
        "good_calib_size": len(good_calib_idx),
        "poor_calib_size": len(poor_calib_idx),
        "val_class_counts": {str(c): int((test_targets[val_idx] == c).sum()) for c in range(10)},
        "unlabelled_overlap_with_val": len(set(unlabelled_idx) & set(val_idx)),
    }
    with open(SPLITS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return splits


def load_array_split(
    dataset: Dataset, indices: list[int], include_labels: bool = False
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Convert a CIFAR-10 subset into a float32 NCHW NumPy array.

    If include_labels is False, labels are explicitly discarded and None is returned.
    """
    n = len(indices)
    x = np.empty((n, 3, 32, 32), dtype=np.float32)
    y = np.empty((n,), dtype=np.int64) if include_labels else None
    for i, idx in enumerate(indices):
        img, label = dataset[idx]
        x[i] = img.numpy()
        if y is not None:
            y[i] = int(label)
    return x, y


def denormalize_image(img_chw: np.ndarray) -> np.ndarray:
    """Convert normalized NCHW/CHW CIFAR-10 tensor back to uint8 HWC for display."""
    mean = np.array(CIFAR10_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(CIFAR10_STD, dtype=np.float32).reshape(3, 1, 1)
    img = img_chw * std + mean
    img = np.clip(img, 0.0, 1.0)
    img = (img.transpose(1, 2, 0) * 255.0).astype(np.uint8)
    return img


def get_train_loader(batch_size: int = 128, subset_indices: list[int] | None = None, seed: int = SEED) -> DataLoader:
    """Return a reproducible CIFAR-10 training DataLoader."""
    train_aug, _, _ = get_cifar10_datasets(download=True)
    ds = Subset(train_aug, subset_indices) if subset_indices is not None else train_aug
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)


def get_val_loader(val_indices: list[int], batch_size: int = 256) -> DataLoader:
    """Return a DataLoader for the labelled validation set."""
    _, _, test_eval = get_cifar10_datasets(download=True)
    return DataLoader(Subset(test_eval, val_indices), batch_size=batch_size, shuffle=False, num_workers=0)
