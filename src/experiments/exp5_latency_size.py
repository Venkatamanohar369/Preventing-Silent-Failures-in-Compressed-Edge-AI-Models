"""Stage 7 (Exp 5): Measure CPU inference latency and on-disk model size for all variants.

Saves results/latency_size.csv and results/latency_size.png.
"""

from __future__ import annotations

import json
import time

import src  # noqa: F401 - initialize torch/onnxruntime DLLs before matplotlib/scipy on Windows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, SEED
from src.data import create_or_load_splits, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner, get_model_size_bytes


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = create_or_load_splits(seed=SEED, force=False)
    _, _, test_eval = get_cifar10_datasets(download=False)

    # Use 1,000 unlabelled images for repeatable CPU timing
    bench_x, _ = load_array_split(test_eval, splits["test_unlabelled_idx"][:1000], include_labels=False)
    n_imgs = len(bench_x)

    with open(MODELS_DIR / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    rows: list[dict] = []
    print(f"=== CPU Latency & Size Benchmark ({n_imgs} images, batch=64, 3 repeats) ===")
    for entry in manifest:
        path = PROJECT_ROOT / entry["model_path"]
        runner = ModelRunner(path)
        size_bytes = get_model_size_bytes(path)
        size_mb = size_bytes / (1024 * 1024)

        # Warmup
        _ = runner.predict_logits(bench_x[:128], batch_size=64)

        times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = runner.predict_logits(bench_x, batch_size=64)
            dt = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt)

        mean_total_ms = float(np.mean(times_ms))
        std_total_ms = float(np.std(times_ms))
        ms_per_img = mean_total_ms / n_imgs
        imgs_per_sec = n_imgs / (mean_total_ms / 1000.0)

        rows.append(
            {
                "name": entry["name"],
                "format": runner.format_name,
                "size_kb": round(size_bytes / 1024.0, 2),
                "size_mb": round(size_mb, 4),
                "total_ms_1000_imgs": round(mean_total_ms, 2),
                "std_ms_1000_imgs": round(std_total_ms, 2),
                "ms_per_image": round(ms_per_img, 4),
                "images_per_sec": round(imgs_per_sec, 1),
            }
        )
        print(
            f"  {entry['name']:22s} | {runner.format_name:8s} | "
            f"{size_mb:6.3f} MB | {ms_per_img:.4f} ms/img | {imgs_per_sec:6.1f} img/s"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "latency_size.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    df_s = df.sort_values("size_mb", ascending=True)
    axes[0].barh(df_s["name"], df_s["size_mb"], color="#457b9d", edgecolor="black", linewidth=0.5)
    axes[0].set_title("Model Size on Disk (MB)")
    axes[0].set_xlabel("Size (MB)")
    axes[0].grid(axis="x", alpha=0.3)

    df_l = df.sort_values("ms_per_image", ascending=True)
    axes[1].barh(df_l["name"], df_l["ms_per_image"], color="#2a9d8f", edgecolor="black", linewidth=0.5)
    axes[1].set_title("CPU Inference Latency (ms / image, batch=64)")
    axes[1].set_xlabel("Latency (ms / image)")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_size.png", dpi=150)
    plt.close(fig)
    print("Saved latency_size.csv and latency_size.png")


if __name__ == "__main__":
    main()
