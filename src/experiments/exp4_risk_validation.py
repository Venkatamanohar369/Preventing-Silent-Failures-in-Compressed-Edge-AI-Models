"""Stage 5 (Exp 4): Validate label-free risk score against true accuracy drop.

Computes:
  - 0-100 risk score and PASS/WARN/BLOCK on the UNLABELLED pool (strictly label-free).
  - True accuracy drop and negative flips on the separate 2,000-image LABELLED set.
  - Spearman & Pearson correlation between risk score and true accuracy drop.
  - Gate detection rate and false-alarm rate (including the harmless reseed variant).

Saves results/validation.csv, results/validation_summary.json, results/validation.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_WARN_THRESHOLD,
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
)
from src.data import create_or_load_splits, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner
from src.metrics import compute_behavioural_metrics, compute_labelled_metrics
from src.risk import compute_risk_score, decide_gate


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = create_or_load_splits(seed=SEED, force=False)
    _, _, test_eval = get_cifar10_datasets(download=False)

    # Disjoint sets
    probe_x, _ = load_array_split(test_eval, splits["test_unlabelled_idx"], include_labels=False)
    val_x, val_y = load_array_split(test_eval, splits["test_val_idx"], include_labels=True)

    with open(MODELS_DIR / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    old_entry = next(m for m in manifest if m["name"] == "baseline_old")
    old_runner = ModelRunner(PROJECT_ROOT / old_entry["model_path"])
    old_probe_probs = old_runner.predict_proba(probe_x)
    old_val_probs = old_runner.predict_proba(val_x)

    rows: list[dict] = []
    for cand in manifest:
        if cand["name"] == "baseline_old":
            continue
        runner = ModelRunner(PROJECT_ROOT / cand["model_path"])
        new_probe_probs = runner.predict_proba(probe_x)
        new_val_probs = runner.predict_proba(val_x)

        # 1. Label-free behavioural score (unlabelled pool ONLY)
        beh = compute_behavioural_metrics(old_probe_probs, new_probe_probs)
        risk_score, contribs = compute_risk_score(beh)
        decision = decide_gate(risk_score, DEFAULT_WARN_THRESHOLD, DEFAULT_BLOCK_THRESHOLD)

        # 2. Ground-truth validation (labelled val set ONLY)
        lbl = compute_labelled_metrics(old_val_probs, new_val_probs, val_y)

        # Define true regression: accuracy drop >= 2.0 percentage points
        true_regression = bool(lbl["acc_drop"] >= 0.02)

        rows.append(
            {
                "name": cand["name"],
                "category": cand["category"],
                "risk_score": round(risk_score, 4),
                "decision": decision,
                "flip_rate": round(beh["flip_rate"], 6),
                "high_conf_flip_rate": round(beh["high_conf_flip_rate"], 6),
                "jsd": round(beh["jsd"], 6),
                "sym_kl": round(beh["sym_kl"], 6),
                "conf_shift": round(beh["conf_shift"], 6),
                "signed_conf_shift": round(beh["signed_conf_shift"], 6),
                "class_dist_shift": round(beh["class_dist_shift"], 6),
                "old_acc": round(lbl["old_acc"], 6),
                "new_acc": round(lbl["new_acc"], 6),
                "acc_drop": round(lbl["acc_drop"], 6),
                "acc_drop_pp": round(lbl["acc_drop"] * 100, 3),
                "negative_flips": int(lbl["negative_flips"]),
                "negative_flip_rate": round(lbl["negative_flip_rate"], 6),
                "positive_flips": int(lbl["positive_flips"]),
                "true_regression_gt2pp": true_regression,
                **{f"contrib_{k}": round(v, 3) for k, v in contribs.items()},
            }
        )

    df = pd.DataFrame(rows).sort_values("risk_score", ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "validation.csv", index=False)

    # Correlation metrics
    sp_acc = spearmanr(df["risk_score"], df["acc_drop"])
    pe_acc = pearsonr(df["risk_score"], df["acc_drop"])
    sp_nf = spearmanr(df["risk_score"], df["negative_flip_rate"])

    # Gate detection rate and false-alarm rate
    regressions = df[df["true_regression_gt2pp"]]
    non_regressions = df[~df["true_regression_gt2pp"]]
    harmless = df[df["name"] == "harmless_reseed"]

    # Blocked OR Warned catches a risky release; also report strict BLOCK-only
    det_block = float((regressions["decision"] == "BLOCK").mean()) if len(regressions) else 0.0
    det_warn_or_block = float(regressions["decision"].isin(["WARN", "BLOCK"]).mean()) if len(regressions) else 0.0
    fa_block = float((non_regressions["decision"] == "BLOCK").mean()) if len(non_regressions) else 0.0
    fa_warn_or_block = float(non_regressions["decision"].isin(["WARN", "BLOCK"]).mean()) if len(non_regressions) else 0.0
    harmless_decision = str(harmless["decision"].iloc[0]) if len(harmless) else "N/A"
    harmless_risk = float(harmless["risk_score"].iloc[0]) if len(harmless) else 0.0

    summary = {
        "n_variants": int(len(df)),
        "warn_threshold": DEFAULT_WARN_THRESHOLD,
        "block_threshold": DEFAULT_BLOCK_THRESHOLD,
        "spearman_risk_vs_acc_drop": round(float(sp_acc.statistic), 4),
        "spearman_pvalue": round(float(sp_acc.pvalue), 6),
        "pearson_risk_vs_acc_drop": round(float(pe_acc.statistic), 4),
        "spearman_risk_vs_neg_flip_rate": round(float(sp_nf.statistic), 4),
        "n_true_regressions_gt2pp": int(len(regressions)),
        "n_non_regressions": int(len(non_regressions)),
        "detection_rate_block": round(det_block, 4),
        "detection_rate_warn_or_block": round(det_warn_or_block, 4),
        "false_alarm_rate_block": round(fa_block, 4),
        "false_alarm_rate_warn_or_block": round(fa_warn_or_block, 4),
        "harmless_reseed_risk_score": round(harmless_risk, 4),
        "harmless_reseed_decision": harmless_decision,
    }
    with open(RESULTS_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Validation Table (Label-Free Risk vs Ground-Truth ΔAcc) ===")
    print(df[["name", "risk_score", "decision", "acc_drop_pp", "negative_flips", "flip_rate"]].to_string(index=False))
    print("\n=== Validation Summary ===")
    print(json.dumps(summary, indent=2))

    # Validation plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    dec_colors = {"PASS": "#2a9d8f", "WARN": "#e9c46a", "BLOCK": "#e76f51"}

    # Panel 1: Risk Score vs True Accuracy Drop
    for _, row in df.iterrows():
        c = dec_colors[row["decision"]]
        axes[0].scatter(row["risk_score"], row["acc_drop_pp"], color=c, s=110, edgecolors="black", zorder=3)
        axes[0].annotate(
            row["name"],
            (row["risk_score"], row["acc_drop_pp"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    axes[0].axvline(DEFAULT_WARN_THRESHOLD, color="#e9c46a", linestyle="--", linewidth=1.4, label=f"WARN ({DEFAULT_WARN_THRESHOLD:.0f})")
    axes[0].axvline(DEFAULT_BLOCK_THRESHOLD, color="#e76f51", linestyle="--", linewidth=1.4, label=f"BLOCK ({DEFAULT_BLOCK_THRESHOLD:.0f})")
    axes[0].axhline(2.0, color="#6c757d", linestyle=":", linewidth=1.2, label="True regression (≥2 pp drop)")
    axes[0].set_title(f"Label-Free Risk Score vs. True ΔAcc\nSpearman r = {summary['spearman_risk_vs_acc_drop']:.3f}")
    axes[0].set_xlabel("Label-Free Risk Score (0–100)")
    axes[0].set_ylabel("True Accuracy Drop (pp, labelled val set)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: Horizontal bar chart of risk scores
    df_plot = df.sort_values("risk_score", ascending=True)
    bar_colors = [dec_colors[d] for d in df_plot["decision"]]
    axes[1].barh(df_plot["name"], df_plot["risk_score"], color=bar_colors, edgecolor="black", linewidth=0.5)
    axes[1].axvline(DEFAULT_WARN_THRESHOLD, color="#e9c46a", linestyle="--", linewidth=1.4)
    axes[1].axvline(DEFAULT_BLOCK_THRESHOLD, color="#e76f51", linestyle="--", linewidth=1.4)
    axes[1].set_title("Release Gate Decision per Candidate Variant")
    axes[1].set_xlabel("Risk Score (0–100)")
    axes[1].set_xlim(0, max(100, float(df_plot["risk_score"].max()) + 10))
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "validation.png", dpi=150)
    plt.close(fig)
    print(f"Saved validation.csv, validation_summary.json, and validation.png")


if __name__ == "__main__":
    main()
