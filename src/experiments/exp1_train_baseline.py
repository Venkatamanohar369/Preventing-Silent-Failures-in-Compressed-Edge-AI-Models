"""Stage 2 (Exp 1): Train compact CIFAR-10 baseline CNN, export ONNX, verify match.

Creates deterministic disjoint splits (8,000 unlabelled probe, 2,000 labelled val)
and saves baseline weights, ONNX export, OpenVINO IR, verification report, and curve.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from src.config import MODELS_DIR, RESULTS_DIR, SEED
from src.data import (
    create_or_load_splits,
    get_cifar10_datasets,
    get_train_loader,
    get_val_loader,
    load_array_split,
    set_seed,
)
from src.models import (
    CompactCNN,
    count_parameters,
    export_to_onnx,
    save_pytorch_model,
    verify_onnx_match,
)


def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader) -> tuple[float, float]:
    """Return (loss, accuracy) on a labelled DataLoader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += len(y)
    return total_loss / max(total, 1), correct / max(total, 1)


def train_model(
    seed: int = SEED,
    epochs: int = 12,
    lr: float = 2e-3,
    batch_size: int = 128,
    save_prefix: str = "baseline_old",
    val_indices: list[int] | None = None,
    use_onecycle: bool = False,
) -> tuple[CompactCNN, list[dict]]:
    """Train CompactCNN on CIFAR-10 CPU with fixed seed and return (model, history)."""
    set_seed(seed)
    train_loader = get_train_loader(batch_size=batch_size, seed=seed)
    val_loader = get_val_loader(val_indices, batch_size=256) if val_indices is not None else None

    model = CompactCNN(num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if use_onecycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader)
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    t_start = time.perf_counter()
    print(f"[train:{save_prefix}] seed={seed}, epochs={epochs}, onecycle={use_onecycle}, params={count_parameters(model):,}")

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            if use_onecycle:
                scheduler.step()

            running_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += len(y)

        if not use_onecycle:
            scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "epoch_sec": ep_sec,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader)
            row["val_loss"] = val_loss
            row["val_acc"] = val_acc
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {ep_sec:.1f}s"
            )
        else:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | {ep_sec:.1f}s"
            )
        history.append(row)

    total_sec = time.perf_counter() - t_start
    print(f"[train:{save_prefix}] done in {total_sec:.1f}s")
    return model, history


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic splits
    splits = create_or_load_splits(seed=SEED, force=False)
    print(
        f"Splits ready: unlabelled_pool={len(splits['test_unlabelled_idx'])}, "
        f"labelled_val={len(splits['test_val_idx'])}, "
        f"good_calib={len(splits['good_calib_idx'])}, "
        f"poor_calib={len(splits['poor_calib_idx'])}"
    )

    # 2. Train baseline OLD model
    model, history = train_model(
        seed=SEED,
        epochs=12,
        lr=2e-3,
        batch_size=128,
        save_prefix="baseline_old",
        val_indices=splits["test_val_idx"],
    )

    # 3. Save PyTorch & export ONNX
    pt_path = MODELS_DIR / "baseline_old.pt"
    onnx_path = MODELS_DIR / "baseline_old.onnx"
    save_pytorch_model(model, pt_path)
    export_to_onnx(model, onnx_path, opset_version=17)

    # Also save OpenVINO FP32 IR for apples-to-apples comparison
    import openvino as ov

    ov_model = ov.convert_model(str(onnx_path))
    ov_path = MODELS_DIR / "baseline_old_ov.xml"
    ov.save_model(ov_model, str(ov_path))

    # 4. Verify ONNX output matches PyTorch on 100 unlabelled images
    _, _, test_eval = get_cifar10_datasets(download=False)
    probe_100, _ = load_array_split(test_eval, splits["test_unlabelled_idx"][:100], include_labels=False)
    verify = verify_onnx_match(model, onnx_path, probe_100)
    verify["pt_size_mb"] = round(pt_path.stat().st_size / (1024 * 1024), 4)
    verify["onnx_size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 4)
    verify["params"] = count_parameters(model)
    verify["final_val_acc"] = history[-1]["val_acc"]
    verify["total_train_sec"] = round(sum(r["epoch_sec"] for r in history), 2)

    with open(RESULTS_DIR / "onnx_verification.json", "w", encoding="utf-8") as f:
        json.dump(verify, f, indent=2)
    print(f"ONNX verification (100 images): {json.dumps(verify, indent=2)}")

    # 5. Save training history CSV and plot
    df_hist = pd.DataFrame(history)
    df_hist.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(df_hist["epoch"], df_hist["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(df_hist["epoch"], df_hist["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title("Baseline CNN Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df_hist["epoch"], df_hist["train_acc"] * 100, label="Train Acc", marker="o")
    axes[1].plot(df_hist["epoch"], df_hist["val_acc"] * 100, label="Val Acc", marker="s")
    axes[1].set_title("Baseline CNN Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curve.png", dpi=150)
    plt.close(fig)
    print(f"Saved baseline artifacts to {MODELS_DIR} and {RESULTS_DIR}")


if __name__ == "__main__":
    main()
