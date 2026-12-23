"""Stage 5 (Exp 4): Validate label-free risk score with TUNING vs. held-out TEST split.

Protocol (strictly leak-free):
  1. Risk scores are computed on the 8,000 UNLABELLED probe images.
  2. True accuracy drop & negative flips are computed on the 2,000 LABELLED val images.
  3. Variants are split into pre-assigned TUNING (13) and held-out TEST (13) groups.
  4. Gate thresholds (WARN, BLOCK) are selected ONLY on TUNING by maximizing
     balanced accuracy (true regression defined as acc_drop >= 2.0 pp).
  5. Spearman correlation, detection rate, and false-alarm rate are reported on
     the unseen TEST group (and ALL 26) with 95% stratified bootstrap CIs (2,000 resamples).

Saves results/validation.csv, results/validation_summary.json, results/validation.png.
"""

from __future__ import annotations

import json

import src  # noqa: F401 - initialize torch/onnxruntime DLLs before matplotlib/scipy on Windows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, SEED
from src.data import create_or_load_splits, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner
from src.metrics import compute_behavioural_metrics, compute_labelled_metrics
from src.risk import compute_risk_score, decide_gate


def select_thresholds_on_tuning(df_tune: pd.DataFrame) -> tuple[float, float]:
    """Choose BLOCK and WARN thresholds strictly on the TUNING group.

    Finds the midpoint threshold maximizing balanced accuracy (TPR + TNR)/2
    for detecting true regressions (acc_drop >= 2.0 pp), breaking ties in
    favor of lower false-alarm rate and then higher margin.
    """
    scores = np.sort(df_tune["risk_score"].to_numpy(dtype=np.float64))
    y_true = df_tune["true_regression_gt2pp"].to_numpy(dtype=bool)
    mids = 0.5 * (scores[:-1] + scores[1:])
    candidates = np.unique(np.concatenate([mids, [scores[0] - 0.5, scores[-1] + 0.5]]))

    best_obj = (-1.0, -1.0, -1.0)
    best_block = 28.0
    for th in candidates:
        pred = df_tune["risk_score"].to_numpy() >= th
        tpr = float(np.mean(pred[y_true])) if np.any(y_true) else 0.0
        tnr = float(np.mean(~pred[~y_true])) if np.any(~y_true) else 0.0
        bacc = 0.5 * (tpr + tnr)
        obj = (round(bacc, 9), round(tnr, 9), float(th))
        if obj > best_obj:
            best_obj = obj
            best_block = float(th)

    # WARN threshold sits 15% below BLOCK (or midpoint to highest tuning non-regression below BLOCK)
    non_reg_below = df_tune.loc[(~y_true) & (df_tune["risk_score"] < best_block), "risk_score"]
    if len(non_reg_below):
        warn_th = round(0.5 * (float(non_reg_below.max()) + best_block), 2)
    else:
        warn_th = round(0.85 * best_block, 2)
    return warn_th, round(best_block, 2)


def stratified_bootstrap_cis(
    df_sub: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Compute 95% stratified bootstrap CIs (2.5th, 97.5th percentiles)."""
    rng = np.random.default_rng(seed)
    reg = df_sub[df_sub["true_regression_gt2pp"]].reset_index(drop=True)
    non_reg = df_sub[~df_sub["true_regression_gt2pp"]].reset_index(drop=True)

    n_pos = len(reg)
    n_neg = len(non_reg)

    sp_vals = []
    det_wb_vals = []
    det_blk_vals = []
    fa_wb_vals = []
    fa_blk_vals = []

    for _ in range(n_boot):
        pos_sample = reg.iloc[rng.integers(0, n_pos, size=n_pos)]
        neg_sample = non_reg.iloc[rng.integers(0, n_neg, size=n_neg)]
        comb = pd.concat([pos_sample, neg_sample], ignore_index=True)

        r_val = spearmanr(comb["risk_score"], comb["acc_drop"]).statistic
        if not np.isnan(r_val):
            sp_vals.append(float(r_val))

        det_wb_vals.append(float(pos_sample["decision"].isin(["WARN", "BLOCK"]).mean()))
        det_blk_vals.append(float((pos_sample["decision"] == "BLOCK").mean()))
        fa_wb_vals.append(float(neg_sample["decision"].isin(["WARN", "BLOCK"]).mean()))
        fa_blk_vals.append(float((neg_sample["decision"] == "BLOCK").mean()))

    def summarize(arr: list[float], point: float) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "point": round(float(point), 4),
            "ci95_low": round(float(np.percentile(a, 2.5)), 4),
            "ci95_high": round(float(np.percentile(a, 97.5)), 4),
        }

    pt_sp = float(spearmanr(df_sub["risk_score"], df_sub["acc_drop"]).statistic)
    pt_det_wb = float(reg["decision"].isin(["WARN", "BLOCK"]).mean())
    pt_det_blk = float((reg["decision"] == "BLOCK").mean())
    pt_fa_wb = float(non_reg["decision"].isin(["WARN", "BLOCK"]).mean())
    pt_fa_blk = float((non_reg["decision"] == "BLOCK").mean())

    return {
        "spearman_risk_vs_acc_drop": summarize(sp_vals, pt_sp),
        "detection_rate_warn_or_block": summarize(det_wb_vals, pt_det_wb),
        "detection_rate_block": summarize(det_blk_vals, pt_det_blk),
        "false_alarm_rate_warn_or_block": summarize(fa_wb_vals, pt_fa_wb),
        "false_alarm_rate_block": summarize(fa_blk_vals, pt_fa_blk),
    }


def evaluate_group(df_group: pd.DataFrame, group_name: str) -> dict:
    """Compute metrics + 95% bootstrap CIs for a variant group."""
    sp_acc = spearmanr(df_group["risk_score"], df_group["acc_drop"])
    pe_acc = pearsonr(df_group["risk_score"], df_group["acc_drop"])
    sp_nf = spearmanr(df_group["risk_score"], df_group["negative_flip_rate"])
    cis = stratified_bootstrap_cis(df_group, n_boot=2000, seed=SEED)
    n_reg = int(df_group["true_regression_gt2pp"].sum())
    n_non = int((~df_group["true_regression_gt2pp"]).sum())
    return {
        "group": group_name,
        "n_variants": int(len(df_group)),
        "n_true_regressions_gt2pp": n_reg,
        "n_non_regressions": n_non,
        "spearman_pvalue": round(float(sp_acc.pvalue), 6),
        "pearson_risk_vs_acc_drop": round(float(pe_acc.statistic), 4),
        "spearman_risk_vs_neg_flip_rate": round(float(sp_nf.statistic), 4),
        **cis,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = create_or_load_splits(seed=SEED, force=False)
    _, _, test_eval = get_cifar10_datasets(download=False)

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

        beh = compute_behavioural_metrics(old_probe_probs, new_probe_probs)
        risk_score, contribs = compute_risk_score(beh)
        lbl = compute_labelled_metrics(old_val_probs, new_val_probs, val_y)
        true_regression = bool(lbl["acc_drop"] >= 0.02)

        rows.append(
            {
                "name": cand["name"],
                "split_group": cand["split_group"],
                "category": cand["category"],
                "risk_score": round(risk_score, 4),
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

    # Select thresholds ONLY on TUNING group
    df_tune = df[df["split_group"] == "tuning"].copy()
    warn_th, block_th = select_thresholds_on_tuning(df_tune)
    df["decision"] = [decide_gate(float(s), warn_th, block_th) for s in df["risk_score"]]

    df.to_csv(RESULTS_DIR / "validation.csv", index=False)

    df_tune = df[df["split_group"] == "tuning"]
    df_test = df[df["split_group"] == "test"]

    tune_stats = evaluate_group(df_tune, "tuning")
    test_stats = evaluate_group(df_test, "test")
    all_stats = evaluate_group(df, "all")

    summary = {
        "threshold_selection_source": "tuning_group_only",
        "warn_threshold": warn_th,
        "block_threshold": block_th,
        "bootstrap_resamples": 2000,
        "test_group": test_stats,
        "tuning_group": tune_stats,
        "all_variants": all_stats,
    }
    with open(RESULTS_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"=== Frozen Thresholds (from TUNING only): WARN >= {warn_th}, BLOCK >= {block_th} ===")
    print(df[["name", "split_group", "risk_score", "decision", "acc_drop_pp", "negative_flips"]].to_string(index=False))
    print("\n=== Validation Summary (Held-Out TEST vs TUNING vs ALL) ===")
    print(json.dumps(summary, indent=2))

    # Plot: 2 panels — Scatter (TUNING vs TEST) + Sorted Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    dec_colors = {"PASS": "#2a9d8f", "WARN": "#e9c46a", "BLOCK": "#e76f51"}
    grp_markers = {"tuning": "o", "test": "D"}

    for grp in ["tuning", "test"]:
        sub = df[df["split_group"] == grp]
        for _, row in sub.iterrows():
            axes[0].scatter(
                row["risk_score"],
                row["acc_drop_pp"],
                color=dec_colors[row["decision"]],
                marker=grp_markers[grp],
                s=95,
                edgecolors="black",
                linewidth=0.9,
                zorder=3,
            )
            if row["split_group"] == "test" or row["risk_score"] > 30:
                axes[0].annotate(
                    row["name"],
                    (row["risk_score"], row["acc_drop_pp"]),
                    textcoords="offset points",
                    xytext=(5, 3),
                    fontsize=7.0,
                )

    # Legend entries for group & decision
    for grp, mk in grp_markers.items():
        axes[0].scatter([], [], color="white", edgecolors="black", marker=mk, s=80, label=f"{grp.upper()} variant")
    axes[0].axvline(warn_th, color="#e9c46a", linestyle="--", linewidth=1.4, label=f"WARN ({warn_th})")
    axes[0].axvline(block_th, color="#e76f51", linestyle="--", linewidth=1.4, label=f"BLOCK ({block_th})")
    axes[0].axhline(2.0, color="#6c757d", linestyle=":", linewidth=1.2, label="True regression (≥2 pp drop)")

    sp_t = test_stats["spearman_risk_vs_acc_drop"]
    axes[0].set_title(
        f"Label-Free Risk Score vs. True ΔAcc ({len(df)} variants)\n"
        f"Held-out TEST Spearman r = {sp_t['point']:.3f} [95% CI {sp_t['ci95_low']:.3f}, {sp_t['ci95_high']:.3f}]"
    )
    axes[0].set_xlabel("Label-Free Risk Score (0–100)")
    axes[0].set_ylabel("True Accuracy Drop (pp, labelled val set)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(alpha=0.3)

    df_plot = df.sort_values("risk_score", ascending=True)
    bar_colors = [dec_colors[d] for d in df_plot["decision"]]
    labels = [f"{r['name']} [{r['split_group'][0].upper()}]" for _, r in df_plot.iterrows()]
    axes[1].barh(labels, df_plot["risk_score"], color=bar_colors, edgecolor="black", linewidth=0.4)
    axes[1].axvline(warn_th, color="#e9c46a", linestyle="--", linewidth=1.4)
    axes[1].axvline(block_th, color="#e76f51", linestyle="--", linewidth=1.4)
    axes[1].set_title("Release Gate Decision per Variant ([T]=Tuning, [T]=Test -> [H] Held-out)")
    axes[1].set_xlabel("Risk Score (0–100)")
    axes[1].set_xlim(0, 108)
    axes[1].tick_params(axis="y", labelsize=7.5)
    axes[1].grid(axis="x", alpha=0.3)

    # Fix bar label suffix clarity: [T]=Tuning, [H]=Held-out Test
    axes[1].set_yticks(range(len(df_plot)))
    axes[1].set_yticklabels([f"{r['name']} [{'T' if r['split_group']=='tuning' else 'H'}]" for _, r in df_plot.iterrows()])
    axes[1].set_title("Release Gate Decision ([T]=Tuning, [H]=Held-Out Test)")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "validation.png", dpi=150)
    plt.close(fig)
    print("Saved validation.csv, validation_summary.json, and validation.png")


if __name__ == "__main__":
    main()
