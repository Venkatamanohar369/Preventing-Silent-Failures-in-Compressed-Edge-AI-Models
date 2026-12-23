"""Stage 4 (Exp 3): Label-free behavioural metrics & informative-image selection ablation.

Strictly uses ONLY the 8,000 UNLABELLED probe images (labels stripped).
Runs 5 selectors across N = 50, 100, 200, 500 with 10 seeds each:
  - Estimates full-pool risk score via importance-weighted sampling (mean & std across 10 seeds).
  - Also measures flip-discovery recall & class coverage for top-N triage selection.

Saves:
  - results/behavioural_metrics_full.csv
  - results/selection_results.csv
  - results/selection_results_detail.csv
  - results/selection.png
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
from scipy.stats import spearmanr

from src.config import (
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
    SELECTION_BUDGETS,
    SELECTION_SEEDS,
)
from src.data import create_or_load_splits, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner
from src.metrics import compute_behavioural_metrics
from src.risk import compute_risk_score, decide_gate
from src.selector import STRATEGIES, sample_with_importance_weights, select_indices

STRATEGY_LABELS = {
    "random": "Random",
    "lowest_confidence": "Lowest Confidence",
    "gini": "Gini (DeepGini)",
    "entropy": "Entropy",
    "disagreement_balanced": "Disagreement Balanced (Proposed)",
}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = create_or_load_splits(seed=SEED, force=False)
    _, _, test_eval = get_cifar10_datasets(download=False)

    # STRICT LABEL-FREE CONTRACT: include_labels=False
    probe_x, _ = load_array_split(test_eval, splits["test_unlabelled_idx"], include_labels=False)
    print(f"Loaded {len(probe_x)} UNLABELLED probe images (labels stripped).")

    with open(MODELS_DIR / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    old_entry = next(m for m in manifest if m["name"] == "baseline_old")
    old_runner = ModelRunner(PROJECT_ROOT / old_entry["model_path"])
    old_probs = old_runner.predict_proba(probe_x)
    old_preds = np.argmax(old_probs, axis=1)

    candidates = [m for m in manifest if m["name"] != "baseline_old"]

    t0 = time.perf_counter()
    full_rows: list[dict] = []
    candidate_probs: dict[str, np.ndarray] = {}

    print("\n=== Full unlabelled-pool behavioural metrics ===")
    for cand in candidates:
        name = cand["name"]
        runner = ModelRunner(PROJECT_ROOT / cand["model_path"])
        new_probs = runner.predict_proba(probe_x)
        candidate_probs[name] = new_probs

        m = compute_behavioural_metrics(old_probs, new_probs)
        score, _ = compute_risk_score(m)
        decision = decide_gate(score)
        row = {
            "name": name,
            "category": cand["category"],
            "risk_score_full": round(score, 4),
            "decision_full": decision,
            **{k: round(v, 6) for k, v in m.items()},
        }
        full_rows.append(row)
        print(
            f"  {name:22s} | flip={m['flip_rate']*100:5.2f}% | "
            f"hc_flip={m['high_conf_flip_rate']*100:5.2f}% | jsd={m['jsd']:.4f} | "
            f"tvd={m['class_dist_shift']:.4f} | risk={score:5.1f} -> {decision}"
        )

    df_full = pd.DataFrame(full_rows)
    df_full.to_csv(RESULTS_DIR / "behavioural_metrics_full.csv", index=False)

    ref_risk = {row["name"]: row["risk_score_full"] for row in full_rows}
    ref_vec = np.array([ref_risk[c["name"]] for c in candidates], dtype=np.float64)

    print("\n=== Selection ablation (5 strategies x 4 budgets x 10 seeds) ===")
    detail_rows: list[dict] = []
    agg_rows: list[dict] = []

    for strategy in STRATEGIES:
        for budget in SELECTION_BUDGETS:
            seed_maes = []
            seed_spearman = []
            seed_bias = []
            seed_flip_recall = []
            seed_class_cov = []

            for s in SELECTION_SEEDS:
                sub_scores = []
                recalls = []
                covs = []
                for cand in candidates:
                    name = cand["name"]
                    new_probs = candidate_probs[name]
                    new_preds = np.argmax(new_probs, axis=1)
                    all_flips = old_preds != new_preds
                    total_flips = int(np.sum(all_flips))

                    # 1. Importance-weighted unbiased risk estimation
                    idx_iw, weights = sample_with_importance_weights(
                        strategy, old_probs, new_probs, budget=budget, seed=s
                    )
                    sub_m = compute_behavioural_metrics(
                        old_probs[idx_iw], new_probs[idx_iw], sample_weights=weights
                    )
                    sub_score, _ = compute_risk_score(sub_m)
                    sub_scores.append(sub_score)

                    # 2. Triage flip discovery recall (top-budget unique indices)
                    idx_triage = select_indices(strategy, old_probs, new_probs, budget=budget, seed=s)
                    found_flips = int(np.sum(all_flips[idx_triage]))
                    flip_recall = found_flips / total_flips if total_flips > 0 else 1.0
                    class_cov = len(np.unique(old_preds[idx_triage])) / 10.0
                    recalls.append(flip_recall)
                    covs.append(class_cov)

                    detail_rows.append(
                        {
                            "strategy": strategy,
                            "budget": budget,
                            "seed": s,
                            "variant": name,
                            "full_risk": ref_risk[name],
                            "subset_risk": sub_score,
                            "abs_error": abs(sub_score - ref_risk[name]),
                            "signed_error": sub_score - ref_risk[name],
                            "flip_recall": flip_recall,
                            "class_coverage": class_cov,
                        }
                    )

                sub_vec = np.array(sub_scores, dtype=np.float64)
                seed_maes.append(float(np.mean(np.abs(sub_vec - ref_vec))))
                seed_bias.append(float(np.mean(sub_vec - ref_vec)))
                seed_spearman.append(float(spearmanr(ref_vec, sub_vec).statistic))
                seed_flip_recall.append(float(np.mean(recalls)))
                seed_class_cov.append(float(np.mean(covs)))

            agg_rows.append(
                {
                    "strategy": strategy,
                    "budget": budget,
                    "mae_mean": round(float(np.mean(seed_maes)), 4),
                    "mae_std": round(float(np.std(seed_maes)), 4),
                    "bias_mean": round(float(np.mean(seed_bias)), 4),
                    "bias_std": round(float(np.std(seed_bias)), 4),
                    "spearman_mean": round(float(np.mean(seed_spearman)), 4),
                    "spearman_std": round(float(np.std(seed_spearman)), 4),
                    "flip_recall_mean": round(float(np.mean(seed_flip_recall)), 4),
                    "flip_recall_std": round(float(np.std(seed_flip_recall)), 4),
                    "class_cov_mean": round(float(np.mean(seed_class_cov)), 4),
                }
            )
            print(
                f"  {strategy:22s} N={budget:3d} | MAE={np.mean(seed_maes):4.2f}±{np.std(seed_maes):4.2f} | "
                f"Spearman={np.mean(seed_spearman):.3f}±{np.std(seed_spearman):.3f} | "
                f"FlipRecall={np.mean(seed_flip_recall)*100:5.2f}%"
            )

    df_detail = pd.DataFrame(detail_rows)
    df_agg = pd.DataFrame(agg_rows)
    df_detail.to_csv(RESULTS_DIR / "selection_results_detail.csv", index=False)
    df_agg.to_csv(RESULTS_DIR / "selection_results.csv", index=False)

    # 3-panel plot: (1) Risk MAE vs N, (2) Rank Spearman vs N, (3) Flip Discovery Recall vs N
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    colors = {
        "random": "#6c757d",
        "lowest_confidence": "#e07a5f",
        "gini": "#d4a373",
        "entropy": "#3d405b",
        "disagreement_balanced": "#2a9d8f",
    }
    markers = {
        "random": "o",
        "lowest_confidence": "^",
        "gini": "s",
        "entropy": "D",
        "disagreement_balanced": "*",
    }

    for strategy in STRATEGIES:
        sub = df_agg[df_agg["strategy"] == strategy].sort_values("budget")
        lw = 2.6 if strategy == "disagreement_balanced" else 1.6
        ms = 10 if strategy == "disagreement_balanced" else 5.5
        axes[0].errorbar(
            sub["budget"],
            sub["mae_mean"],
            yerr=sub["mae_std"],
            label=STRATEGY_LABELS[strategy],
            color=colors[strategy],
            marker=markers[strategy],
            linewidth=lw,
            markersize=ms,
            capsize=3,
        )
        axes[1].errorbar(
            sub["budget"],
            sub["spearman_mean"],
            yerr=sub["spearman_std"],
            label=STRATEGY_LABELS[strategy],
            color=colors[strategy],
            marker=markers[strategy],
            linewidth=lw,
            markersize=ms,
            capsize=3,
        )
        axes[2].errorbar(
            sub["budget"],
            sub["flip_recall_mean"] * 100.0,
            yerr=sub["flip_recall_std"] * 100.0,
            label=STRATEGY_LABELS[strategy],
            color=colors[strategy],
            marker=markers[strategy],
            linewidth=lw,
            markersize=ms,
            capsize=3,
        )

    axes[0].set_title("Risk Score MAE vs. Full Pool\n(Lower is Better)")
    axes[0].set_xlabel("Selected Unlabelled Images (N)")
    axes[0].set_ylabel("Risk Score MAE (0–100)")
    axes[0].set_xticks(SELECTION_BUDGETS)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Risk-Ranking Agreement vs. Full Pool\n(Higher is Better)")
    axes[1].set_xlabel("Selected Unlabelled Images (N)")
    axes[1].set_ylabel("Spearman r (10 seeds)")
    axes[1].set_xticks(SELECTION_BUDGETS)
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Prediction-Flip Discovery Recall\n(Higher is Better)")
    axes[2].set_xlabel("Selected Unlabelled Images (N)")
    axes[2].set_ylabel("Flips Captured (%)")
    axes[2].set_xticks(SELECTION_BUDGETS)
    axes[2].grid(alpha=0.3)

    axes[2].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "selection.png", dpi=150)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved selection_results.csv and selection.png in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
