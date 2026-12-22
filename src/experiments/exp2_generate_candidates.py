"""Stage 3 (Exp 2): Generate candidate NEW model variants and record true accuracy.

Variants created:
  1. harmless_reseed      - Harmless update: retrained with a different random seed
  2. int8_good_calib      - OpenVINO/NNCF INT8 PTQ with 500 stratified images
  3. int8_poor_calib      - OpenVINO/NNCF INT8 PTQ with 10 single-class images
  4. prune_moderate       - Moderate L1 unstructured pruning (30%)
  5. prune_heavy          - Heavy L1 unstructured pruning (70%)
  6. finetune_imbalanced  - Fine-tuned on strongly class-imbalanced data
  7. temp_shift_silent    - Silent calibration drift (temperature T=2.5)
  8. class_bias_shift     - Silent head drift (+1.5 cat bias, -1.0 dog bias)
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import nncf
import numpy as np
import openvino as ov
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from src.config import ALT_SEED, MODELS_DIR, RESULTS_DIR, SEED
from src.data import (
    create_or_load_splits,
    get_cifar10_datasets,
    get_train_loader,
    load_array_split,
    set_seed,
)
from src.experiments.exp1_train_baseline import train_model
from src.inference import ModelRunner, get_model_size_bytes
from src.models import export_to_onnx, load_pytorch_model, save_pytorch_model


def make_pruned_model(base_model: nn.Module, amount: float) -> nn.Module:
    """Apply L1 unstructured pruning to Conv2d and Linear weights and make permanent."""
    model = copy.deepcopy(base_model)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    model.eval()
    return model


def make_imbalanced_finetune(base_model: nn.Module, seed: int = SEED) -> nn.Module:
    """Fine-tune briefly on a heavily class-imbalanced CIFAR-10 subset."""
    set_seed(seed + 77)
    _, train_eval, _ = get_cifar10_datasets(download=False)
    targets = np.array(train_eval.targets)
    rng = np.random.default_rng(seed + 77)

    keep_indices: list[int] = []
    for cls in range(10):
        cls_idx = np.where(targets == cls)[0]
        # Keep 1,000 samples for classes 0-4, only 40 samples for classes 5-9
        k = 1000 if cls < 5 else 40
        chosen = rng.choice(cls_idx, size=k, replace=False)
        keep_indices.extend(chosen.tolist())

    loader = get_train_loader(batch_size=128, subset_indices=keep_indices, seed=seed + 77)
    model = copy.deepcopy(base_model)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(2):
        running = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
        print(f"  [finetune_imbalanced] epoch {epoch+1}/2 loss={running/len(loader):.4f}")

    model.eval()
    return model


def make_nncf_int8(
    onnx_path: Path,
    calib_images: np.ndarray,
    out_xml_path: Path,
    preset: nncf.QuantizationPreset = nncf.QuantizationPreset.MIXED,
    fast_bias_correction: bool = True,
) -> Path:
    """Quantize an ONNX model to OpenVINO INT8 IR using NNCF post-training quantization."""
    ov_model = ov.convert_model(str(onnx_path))

    # Provide calibration samples as individual (1, 3, 32, 32) arrays
    calib_data = [calib_images[i : i + 1] for i in range(len(calib_images))]
    dataset = nncf.Dataset(calib_data, lambda item: item)

    quantized = nncf.quantize(
        ov_model,
        dataset,
        preset=preset,
        subset_size=len(calib_data),
        fast_bias_correction=fast_bias_correction,
    )
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized, str(out_xml_path))
    return out_xml_path


def make_temp_shift(base_model: nn.Module, temperature: float = 2.5) -> nn.Module:
    """Scale logits by 1/temperature to simulate silent calibration drift."""
    model = copy.deepcopy(base_model)
    model.logit_scale.fill_(1.0 / temperature)
    model.eval()
    return model


def make_class_bias_shift(base_model: nn.Module) -> nn.Module:
    """Add subtle class-level logit bias (+1.5 cat [3], -1.0 dog [5], +0.8 bird [2])."""
    model = copy.deepcopy(base_model)
    bias = torch.zeros(10, dtype=torch.float32)
    bias[3] = 1.5   # cat
    bias[5] = -1.0  # dog
    bias[2] = 0.8   # bird
    model.logit_bias.copy_(bias)
    model.eval()
    return model


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = create_or_load_splits(seed=SEED, force=False)
    baseline_pt = MODELS_DIR / "baseline_old.pt"
    baseline_onnx = MODELS_DIR / "baseline_old.onnx"
    if not baseline_pt.exists():
        raise FileNotFoundError("Run exp1_train_baseline.py first.")

    base_model = load_pytorch_model(baseline_pt)
    _, train_eval, test_eval = get_cifar10_datasets(download=False)

    # Calibration image arrays
    good_calib_x, _ = load_array_split(train_eval, splits["good_calib_idx"], include_labels=False)
    poor_calib_x, _ = load_array_split(train_eval, splits["poor_calib_idx"], include_labels=False)

    # Labelled validation set (used ONLY to record ground-truth accuracy in variants.csv)
    val_x, val_y = load_array_split(test_eval, splits["test_val_idx"], include_labels=True)

    variants: list[dict] = []

    def register_variant(
        name: str,
        category: str,
        is_risky: bool,
        model_path: Path,
        description: str,
    ) -> None:
        runner = ModelRunner(model_path)
        probs = runner.predict_proba(val_x)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == val_y))
        size_mb = get_model_size_bytes(model_path) / (1024 * 1024)
        print(f"  -> {name:22s} | format={runner.format_name:8s} | size={size_mb:.3f} MB | val_acc={acc*100:.2f}%")
        variants.append(
            {
                "name": name,
                "category": category,
                "is_risky_ground_truth": is_risky,
                "format": runner.format_name,
                "model_path": str(model_path.relative_to(MODELS_DIR.parent)).replace("\\", "/"),
                "size_mb": round(size_mb, 4),
                "val_acc": round(acc, 6),
                "description": description,
            }
        )

    print("=== Generating candidate models ===")
    t0 = time.perf_counter()

    # 0. Reference baseline (not evaluated as a candidate in risk gate)
    register_variant(
        name="baseline_old",
        category="baseline",
        is_risky=False,
        model_path=baseline_onnx,
        description="Original FP32 baseline CNN trained with seed 42 (ONNX)",
    )

    # 1. Harmless retrained model (different random seed)
    print("\n[1/8] harmless_reseed (training with ALT_SEED=123)")
    reseed_model, _ = train_model(
        seed=ALT_SEED,
        epochs=12,
        lr=2e-3,
        batch_size=128,
        save_prefix="harmless_reseed",
        val_indices=splits["test_val_idx"],
    )
    p_pt = MODELS_DIR / "harmless_reseed.pt"
    p_onnx = MODELS_DIR / "harmless_reseed.onnx"
    save_pytorch_model(reseed_model, p_pt)
    export_to_onnx(reseed_model, p_onnx)
    register_variant(
        name="harmless_reseed",
        category="harmless",
        is_risky=False,
        model_path=p_onnx,
        description="Retrained baseline with different random seed (123); benign update",
    )

    # 2. INT8 with good calibration set (500 stratified images)
    print("\n[2/8] int8_good_calib (NNCF INT8, 500 stratified images)")
    p_int8_good = MODELS_DIR / "int8_good_calib.xml"
    make_nncf_int8(
        baseline_onnx,
        good_calib_x,
        p_int8_good,
        preset=nncf.QuantizationPreset.MIXED,
        fast_bias_correction=True,
    )
    register_variant(
        name="int8_good_calib",
        category="compression_benign",
        is_risky=False,
        model_path=p_int8_good,
        description="OpenVINO NNCF INT8 PTQ calibrated on 500 stratified train images",
    )

    # 3. INT8 with very poor calibration set (10 images, class 0 only, no bias correction)
    print("\n[3/8] int8_poor_calib (NNCF INT8, 10 airplane-only images, no bias correction)")
    p_int8_poor = MODELS_DIR / "int8_poor_calib.xml"
    make_nncf_int8(
        baseline_onnx,
        poor_calib_x,
        p_int8_poor,
        preset=nncf.QuantizationPreset.PERFORMANCE,
        fast_bias_correction=False,
    )
    register_variant(
        name="int8_poor_calib",
        category="compression_faulty",
        is_risky=True,
        model_path=p_int8_poor,
        description="OpenVINO NNCF INT8 PTQ calibrated on only 10 single-class images",
    )

    # 4. Moderate pruning (30%)
    print("\n[4/8] prune_moderate (30% L1 unstructured)")
    m_pm = make_pruned_model(base_model, amount=0.30)
    save_pytorch_model(m_pm, MODELS_DIR / "prune_moderate.pt")
    p_pm = MODELS_DIR / "prune_moderate.onnx"
    export_to_onnx(m_pm, p_pm)
    register_variant(
        name="prune_moderate",
        category="pruning",
        is_risky=False,
        model_path=p_pm,
        description="30% L1 unstructured pruning without fine-tuning",
    )

    # 5. Heavy pruning (70%)
    print("\n[5/8] prune_heavy (70% L1 unstructured)")
    m_ph = make_pruned_model(base_model, amount=0.70)
    save_pytorch_model(m_ph, MODELS_DIR / "prune_heavy.pt")
    p_ph = MODELS_DIR / "prune_heavy.onnx"
    export_to_onnx(m_ph, p_ph)
    register_variant(
        name="prune_heavy",
        category="pruning",
        is_risky=True,
        model_path=p_ph,
        description="70% L1 unstructured pruning without fine-tuning",
    )

    # 6. Fine-tuned on class-imbalanced data
    print("\n[6/8] finetune_imbalanced (2 epochs skewed classes 0-4 vs 5-9)")
    m_imb = make_imbalanced_finetune(base_model, seed=SEED)
    save_pytorch_model(m_imb, MODELS_DIR / "finetune_imbalanced.pt")
    p_imb = MODELS_DIR / "finetune_imbalanced.onnx"
    export_to_onnx(m_imb, p_imb)
    register_variant(
        name="finetune_imbalanced",
        category="drift_data",
        is_risky=True,
        model_path=p_imb,
        description="Fine-tuned for 2 epochs on heavily skewed classes (0-4: 1000, 5-9: 40)",
    )

    # 7. Silent calibration drift (temperature T=2.5)
    print("\n[7/8] temp_shift_silent (T=2.5)")
    m_temp = make_temp_shift(base_model, temperature=2.5)
    save_pytorch_model(m_temp, MODELS_DIR / "temp_shift_silent.pt")
    p_temp = MODELS_DIR / "temp_shift_silent.onnx"
    export_to_onnx(m_temp, p_temp)
    register_variant(
        name="temp_shift_silent",
        category="silent_drift",
        is_risky=False,  # Accuracy unchanged, confidence degraded — we report honestly!
        model_path=p_temp,
        description="Silent temperature scaling drift (T=2.5); accuracy unchanged, confidence shifted",
    )

    # 8. Silent class-bias shift
    print("\n[8/8] class_bias_shift (+1.5 cat, -1.0 dog, +0.8 bird)")
    m_bias = make_class_bias_shift(base_model)
    save_pytorch_model(m_bias, MODELS_DIR / "class_bias_shift.pt")
    p_bias = MODELS_DIR / "class_bias_shift.onnx"
    export_to_onnx(m_bias, p_bias)
    register_variant(
        name="class_bias_shift",
        category="silent_drift",
        is_risky=True,
        model_path=p_bias,
        description="Silent logit bias shift favoring cat (+1.5), bird (+0.8) over dog (-1.0)",
    )

    df = pd.DataFrame(variants)
    base_acc = float(df.loc[df["name"] == "baseline_old", "val_acc"].iloc[0])
    df["acc_drop"] = (base_acc - df["val_acc"]).round(6)
    df.to_csv(RESULTS_DIR / "variants.csv", index=False)

    with open(MODELS_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(variants, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\n=== Saved {len(variants)} model entries in {elapsed:.1f}s to results/variants.csv ===")
    print(df[["name", "category", "format", "size_mb", "val_acc", "acc_drop"]].to_string(index=False))


if __name__ == "__main__":
    main()
