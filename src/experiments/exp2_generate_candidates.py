"""Stage 3 (Exp 2): Generate 26 candidate NEW model variants and record true accuracy.

Variants created (26 NEW + 1 reference baseline = 27 total):
  Harmless updates (5):
    - harmless_reseed_123    (reuses 12-epoch retrain with seed 123)
    - harmless_reseed_202    (8-epoch OneCycle retrain with seed 202)
    - harmless_reseed_303    (8-epoch OneCycle retrain with seed 303)
    - harmless_reseed_404    (8-epoch OneCycle retrain with seed 404)
    - harmless_ft_clean      (1-epoch clean balanced fine-tune, lr=2e-4)
  Pruning sweep (7):
    - prune_10, prune_20, prune_30, prune_40, prune_50, prune_60, prune_70
  Class-bias shift sweep (3):
    - class_bias_mild, class_bias_medium, class_bias_strong
  Temperature shift sweep (3):
    - temp_shift_1_5, temp_shift_2_5, temp_shift_4_0
  Imbalanced fine-tuning sweep (3):
    - finetune_imb_mild (300/cls tail), finetune_imb_medium (100/cls tail), finetune_imb_severe (40/cls tail)
  Quantization variants (5):
    - int8_good_calib (NNCF INT8, 500 stratified images)
    - int8_medium_calib (NNCF INT8, 50 stratified images)
    - int8_poor_calib (NNCF INT8, 10 single-class images, no fast bias corr)
    - quant_int4_weights (4-bit symmetric per-channel weight quantization)
    - quant_int3_weights (3-bit symmetric per-channel weight quantization)

Each variant is pre-assigned deterministically to `tuning` (13) or `test` (13)
for leak-free threshold selection and held-out validation.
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


def make_weight_quant_model(base_model: nn.Module, bits: int) -> nn.Module:
    """Apply symmetric per-channel weight-only quantization (e.g., INT4 or INT3)."""
    model = copy.deepcopy(base_model)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name and param.ndim >= 2:
                reduce_dims = tuple(range(1, param.ndim))
                max_abs = param.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
                scale = max_abs / float(qmax)
                q = torch.round(param / scale).clamp(qmin, qmax) * scale
                param.copy_(q)
    model.eval()
    return model


def make_clean_finetune(base_model: nn.Module, seed: int = SEED + 11) -> nn.Module:
    """Fine-tune 1 epoch on balanced CIFAR-10 data with low lr (benign update)."""
    set_seed(seed)
    loader = get_train_loader(batch_size=128, seed=seed)
    model = copy.deepcopy(base_model)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    running = 0.0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        running += float(loss.item())
    print(f"  [harmless_ft_clean] epoch 1/1 loss={running/len(loader):.4f}")
    model.eval()
    return model


def make_imbalanced_finetune(
    base_model: nn.Module, tail_count: int, seed: int = SEED
) -> nn.Module:
    """Fine-tune briefly on a class-imbalanced CIFAR-10 subset (classes 5-9 have `tail_count`)."""
    set_seed(seed + tail_count)
    _, train_eval, _ = get_cifar10_datasets(download=False)
    targets = np.array(train_eval.targets)
    rng = np.random.default_rng(seed + tail_count)

    keep_indices: list[int] = []
    for cls in range(10):
        cls_idx = np.where(targets == cls)[0]
        k = 1000 if cls < 5 else tail_count
        chosen = rng.choice(cls_idx, size=k, replace=False)
        keep_indices.extend(chosen.tolist())

    loader = get_train_loader(batch_size=128, subset_indices=keep_indices, seed=seed + tail_count)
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
        print(f"  [finetune_imb_tail={tail_count}] epoch {epoch+1}/2 loss={running/len(loader):.4f}")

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


def make_temp_shift(base_model: nn.Module, temperature: float) -> nn.Module:
    """Scale logits by 1/temperature to simulate silent calibration drift."""
    model = copy.deepcopy(base_model)
    model.logit_scale.fill_(1.0 / temperature)
    model.eval()
    return model


def make_class_bias_shift(base_model: nn.Module, scale: float) -> nn.Module:
    """Add scaled class-level logit bias favoring cat/bird over dog."""
    model = copy.deepcopy(base_model)
    bias = torch.zeros(10, dtype=torch.float32)
    bias[3] = 1.5 * scale   # cat
    bias[5] = -1.0 * scale  # dog
    bias[2] = 0.8 * scale   # bird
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

    # Calibration arrays
    good_calib_x, _ = load_array_split(train_eval, splits["good_calib_idx"], include_labels=False)
    medium_calib_x = good_calib_x[:50]  # 50 stratified images
    poor_calib_x, _ = load_array_split(train_eval, splits["poor_calib_idx"], include_labels=False)

    # Labelled validation set (ground truth recorded ONLY in variants.csv)
    val_x, val_y = load_array_split(test_eval, splits["test_val_idx"], include_labels=True)

    variants: list[dict] = []

    def register_variant(
        name: str,
        category: str,
        split_group: str,
        model_path: Path,
        description: str,
    ) -> None:
        runner = ModelRunner(model_path)
        probs = runner.predict_proba(val_x)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == val_y))
        size_mb = get_model_size_bytes(model_path) / (1024 * 1024)
        print(
            f"  -> {name:24s} | group={split_group:8s} | {runner.format_name:8s} | "
            f"{size_mb:.3f} MB | val_acc={acc*100:.2f}%"
        )
        variants.append(
            {
                "name": name,
                "category": category,
                "split_group": split_group,
                "format": runner.format_name,
                "model_path": str(model_path.relative_to(MODELS_DIR.parent)).replace("\\", "/"),
                "size_mb": round(size_mb, 4),
                "val_acc": round(acc, 6),
                "description": description,
            }
        )

    print("=== Generating 26 candidate NEW model variants ===")
    t0 = time.perf_counter()

    # 0. Reference baseline
    register_variant(
        name="baseline_old",
        category="baseline",
        split_group="baseline",
        model_path=baseline_onnx,
        description="Original FP32 baseline CNN trained with seed 42 (ONNX)",
    )

    # 1. Harmless updates (4 independent reseeds + 1 clean fine-tune)
    # Reuse existing seed=123 retrain if present; otherwise train it
    p_reseed_123 = MODELS_DIR / "harmless_reseed.onnx"
    if not p_reseed_123.exists():
        m123, _ = train_model(seed=ALT_SEED, epochs=12, lr=2e-3, save_prefix="harmless_reseed", val_indices=splits["test_val_idx"])
        save_pytorch_model(m123, MODELS_DIR / "harmless_reseed.pt")
        export_to_onnx(m123, p_reseed_123)
    register_variant(
        name="harmless_reseed_123",
        category="harmless",
        split_group="tuning",
        model_path=p_reseed_123,
        description="Retrained baseline with seed 123 (12 epochs CosineAnnealingLR)",
    )

    reseed_specs = [
        ("harmless_reseed_202", 202, "tuning"),
        ("harmless_reseed_303", 303, "test"),
        ("harmless_reseed_404", 404, "test"),
    ]
    for r_name, r_seed, r_group in reseed_specs:
        r_onnx = MODELS_DIR / f"{r_name}.onnx"
        if not r_onnx.exists():
            print(f"\n[reseed] Training {r_name} (seed={r_seed}, 8 epochs OneCycleLR)")
            m_r, _ = train_model(
                seed=r_seed,
                epochs=8,
                lr=4e-3,
                batch_size=128,
                save_prefix=r_name,
                val_indices=splits["test_val_idx"],
                use_onecycle=True,
            )
            save_pytorch_model(m_r, MODELS_DIR / f"{r_name}.pt")
            export_to_onnx(m_r, r_onnx)
        register_variant(
            name=r_name,
            category="harmless",
            split_group=r_group,
            model_path=r_onnx,
            description=f"Retrained baseline with seed {r_seed} (8 epochs OneCycleLR)",
        )

    p_ft_clean = MODELS_DIR / "harmless_ft_clean.onnx"
    if not p_ft_clean.exists():
        m_ftc = make_clean_finetune(base_model, seed=SEED + 11)
        export_to_onnx(m_ftc, p_ft_clean)
    register_variant(
        name="harmless_ft_clean",
        category="harmless",
        split_group="test",
        model_path=p_ft_clean,
        description="1-epoch balanced clean fine-tuning (lr=2e-4)",
    )

    # 2. Pruning sweep: 10, 20, 30, 40, 50, 60, 70%
    prune_specs = [
        (10, "tuning"),
        (20, "test"),
        (30, "tuning"),
        (40, "test"),
        (50, "tuning"),
        (60, "test"),
        (70, "test"),
    ]
    for pct, group in prune_specs:
        p_pr = MODELS_DIR / f"prune_{pct}.onnx"
        m_pr = make_pruned_model(base_model, amount=pct / 100.0)
        export_to_onnx(m_pr, p_pr)
        register_variant(
            name=f"prune_{pct}",
            category="pruning",
            split_group=group,
            model_path=p_pr,
            description=f"{pct}% L1 unstructured pruning without fine-tuning",
        )

    # 3. Class-bias shift sweep (3 strengths)
    bias_specs = [
        ("class_bias_mild", 0.5, "tuning"),
        ("class_bias_medium", 1.0, "test"),
        ("class_bias_strong", 1.5, "tuning"),
    ]
    for b_name, b_scale, group in bias_specs:
        p_b = MODELS_DIR / f"{b_name}.onnx"
        m_b = make_class_bias_shift(base_model, scale=b_scale)
        export_to_onnx(m_b, p_b)
        register_variant(
            name=b_name,
            category="silent_drift",
            split_group=group,
            model_path=p_b,
            description=f"Silent class-bias shift (scale={b_scale}: +{1.5*b_scale:.2f} cat, -{1.0*b_scale:.2f} dog, +{0.8*b_scale:.2f} bird)",
        )

    # 4. Temperature shift sweep (3 values)
    temp_specs = [
        ("temp_shift_1_5", 1.5, "tuning"),
        ("temp_shift_2_5", 2.5, "test"),
        ("temp_shift_4_0", 4.0, "tuning"),
    ]
    for t_name, temp_val, group in temp_specs:
        p_t = MODELS_DIR / f"{t_name}.onnx"
        m_t = make_temp_shift(base_model, temperature=temp_val)
        export_to_onnx(m_t, p_t)
        register_variant(
            name=t_name,
            category="silent_drift",
            split_group=group,
            model_path=p_t,
            description=f"Silent temperature scaling drift (T={temp_val}); accuracy unchanged",
        )

    # 5. Imbalanced fine-tuning sweep (3 imbalance levels)
    imb_specs = [
        ("finetune_imb_mild", 300, "tuning"),
        ("finetune_imb_medium", 100, "test"),
        ("finetune_imb_severe", 40, "tuning"),
    ]
    for i_name, tail_k, group in imb_specs:
        p_i = MODELS_DIR / f"{i_name}.onnx"
        m_i = make_imbalanced_finetune(base_model, tail_count=tail_k, seed=SEED)
        export_to_onnx(m_i, p_i)
        register_variant(
            name=i_name,
            category="drift_data",
            split_group=group,
            model_path=p_i,
            description=f"2-epoch skewed fine-tune (classes 0-4: 1000, classes 5-9: {tail_k})",
        )

    # 6. Quantization variants (good, medium, poor INT8 + harder INT4/INT3 weight quant)
    p_int8_good = MODELS_DIR / "int8_good_calib.xml"
    make_nncf_int8(baseline_onnx, good_calib_x, p_int8_good, preset=nncf.QuantizationPreset.MIXED, fast_bias_correction=True)
    register_variant(
        name="int8_good_calib",
        category="quantization",
        split_group="tuning",
        model_path=p_int8_good,
        description="OpenVINO NNCF INT8 PTQ calibrated on 500 stratified images",
    )

    p_int8_med = MODELS_DIR / "int8_medium_calib.xml"
    make_nncf_int8(baseline_onnx, medium_calib_x, p_int8_med, preset=nncf.QuantizationPreset.PERFORMANCE, fast_bias_correction=True)
    register_variant(
        name="int8_medium_calib",
        category="quantization",
        split_group="test",
        model_path=p_int8_med,
        description="OpenVINO NNCF INT8 PTQ calibrated on 50 stratified images",
    )

    p_int8_poor = MODELS_DIR / "int8_poor_calib.xml"
    make_nncf_int8(baseline_onnx, poor_calib_x, p_int8_poor, preset=nncf.QuantizationPreset.PERFORMANCE, fast_bias_correction=False)
    register_variant(
        name="int8_poor_calib",
        category="quantization",
        split_group="test",
        model_path=p_int8_poor,
        description="OpenVINO NNCF INT8 PTQ calibrated on 10 single-class images",
    )

    p_q4 = MODELS_DIR / "quant_int4_weights.onnx"
    m_q4 = make_weight_quant_model(base_model, bits=4)
    export_to_onnx(m_q4, p_q4)
    register_variant(
        name="quant_int4_weights",
        category="quantization",
        split_group="tuning",
        model_path=p_q4,
        description="Symmetric per-channel 4-bit (INT4) weight quantization",
    )

    p_q3 = MODELS_DIR / "quant_int3_weights.onnx"
    m_q3 = make_weight_quant_model(base_model, bits=3)
    export_to_onnx(m_q3, p_q3)
    register_variant(
        name="quant_int3_weights",
        category="quantization",
        split_group="test",
        model_path=p_q3,
        description="Symmetric per-channel 3-bit (INT3) weight quantization",
    )

    df = pd.DataFrame(variants)
    base_acc = float(df.loc[df["name"] == "baseline_old", "val_acc"].iloc[0])
    df["acc_drop"] = (base_acc - df["val_acc"]).round(6)
    df.to_csv(RESULTS_DIR / "variants.csv", index=False)

    with open(MODELS_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(variants, f, indent=2)

    elapsed = time.perf_counter() - t0
    n_tuning = int((df["split_group"] == "tuning").sum())
    n_test = int((df["split_group"] == "test").sum())
    print(f"\n=== Saved {len(variants)} entries (tuning={n_tuning}, test={n_test}) in {elapsed:.1f}s ===")
    print(df[["name", "split_group", "category", "format", "val_acc", "acc_drop"]].to_string(index=False))


if __name__ == "__main__":
    main()
