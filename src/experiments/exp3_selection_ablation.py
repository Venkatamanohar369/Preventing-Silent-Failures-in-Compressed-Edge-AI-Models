"""Stage 4 (Exp 3): Label-free behavioural metrics & informative-image selection ablation.

Strictly uses ONLY the 8,000 UNLABELLED probe images (labels stripped).
Runs 5 selectors across N = 50, 100, 200, 500 with 10 seeds each.
Saves:
  - results/behavioural_metrics_full.csv
  - results/selection_results.csv (mean and std per strategy & budget)
  - results/selection_results_detail.csv (per-variant/seed rows)
  - results/selection.png
"""

from __future__ import annotations

import json
import time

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
from src.selector import STRATEGIES, select_indices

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
            f"sym_kl={m['sym_kl']:.4f} | risk={score:5.1f} -> {decision}"
        )

    df_full = pd.DataFrame(full_rows)
    df_full.to_csv(RESULTS_DIR / "behavioural_metrics_full.csv", index=False)

    # Full-pool ground reference risk vector (for subset reproduction check)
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

            for s in SELECTION_SEEDS:
                sub_scores = []
                for cand in candidates:
                    name = cand["name"]
                    new_probs = candidate_probs[name]
                    idx = select_indices(strategy, old_probs, new_probs, budget=budget, seed=s)
                    sub_m = compute_behavioural_metrics(old_probs[idx], new_probs[idx])
                    sub_score, _ = compute_risk_score(sub_m)
                    sub_scores.append(sub_score)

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
                            "subset_flip_rate": sub_m["flip_rate"],
                            "subset_jsd": sub_m["jsd"],
                        }
                    )

                sub_vec = np.array(sub_scores, dtype=np.float64)
                mae = float(np.mean(np.abs(sub_vec - ref_vec)))
                bias = float(np.mean(sub_vec - ref_vec))
                corr = float(spearmanr(ref_vec, sub_vec).statistic)
                seed_maes.append(mae)
                seed_bias.append(bias)
                seed_spearman.append(corr)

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
                }
            )
            print(
                f"  {strategy:22s} N={budget:3d} | MAE={np.mean(seed_maes):5.2f}±{np.std(seed_maes):4.2f} | "
                f"Spearman={np.mean(seed_spearman):.3f}±{np.std(seed_spearman):.3f}"
            )

    df_detail = pd.DataFrame(detail_rows)
    df_agg = pd.DataFrame(agg_rows)
    df_detail.to_csv(RESULTS_DIR / "selection_results_detail.csv", index=False)
    df_agg.to_csv(RESULTS_DIR / "selection_results.csv", index=False)

    # Plot: 2 panels — (1) Ranking correlation vs N, (2) Risk MAE vs N
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {
        "random": "#6c757d",
        "lowest_confidence": "#e07a5f",
        "gini": "#f2cc8f",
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
        lw = 2.6 if strategy == "disagreement_balanced" else 1.7
        ms = 10 if strategy == "disagreement_balanced" else 6
        axes[0].errorbar(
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
        axes[1].errorbar(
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

    axes[0].set_title("Risk-Ranking Agreement vs. Full Pool (Higher is Better)")
    axes[0].set_xlabel("Selected Unlabelled Images (N)")
    axes[0].set_ylabel("Spearman Correlation (10 seeds)")
    axes[0].set_xticks(SELECTION_BUDGETS)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Mean Abs Error vs. Full-Pool Risk Score (Lower is Better)")
    axes[1].set_xlabel("Selected Unlabelled Images (N)")
    axes[1].set_ylabel("Risk Score MAE (0–100 scale)")
    axes[1].set_xticks(SELECTION_BUDGETS)
    axes[1].grid(alpha=0.3)

    axes[1].legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "selection.png", dpi=150)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved selection_results.csv and selection.png in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
