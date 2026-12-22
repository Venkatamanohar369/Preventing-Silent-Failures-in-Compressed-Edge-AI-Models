"""Streamlit dashboard for LabelFree-RegTest.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime  # noqa: F401 - import before streamlit/pyarrow to avoid Windows DLL init conflict
import pandas as pd
import torch  # noqa: F401 - import before streamlit/pyarrow to avoid Windows DLL init conflict
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    CIFAR10_CLASSES,
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_WARN_THRESHOLD,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
)
from src.data import create_or_load_splits, denormalize_image, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner
from src.metrics import compute_behavioural_metrics, js_divergence
from src.risk import compute_risk_score, decide_gate
from src.selector import STRATEGIES, select_indices

st.set_page_config(page_title="LabelFree-RegTest Dashboard", page_icon="🛡️", layout="wide")


@st.cache_data(show_spinner=False)
def load_manifest() -> list[dict]:
    manifest_path = MODELS_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_probe_images(limit: int = 1000) -> np.ndarray:
    splits = create_or_load_splits(seed=SEED, force=False)
    _, _, test_eval = get_cifar10_datasets(download=True)
    x, _ = load_array_split(test_eval, splits["test_unlabelled_idx"][:limit], include_labels=False)
    return x


@st.cache_data(show_spinner="Running CPU inference...")
def run_model_probs(model_rel_path: str, limit: int = 1000) -> np.ndarray:
    x = load_probe_images(limit=limit)
    runner = ModelRunner(ROOT / model_rel_path)
    return runner.predict_proba(x)


def badge_html(decision: str, score: float) -> str:
    colors = {
        "PASS": ("#1b4332", "#d8f3dc", "PASS"),
        "WARN": ("#6c4f00", "#fff3cd", "WARN"),
        "BLOCK": ("#7f1d1d", "#fee2e2", "BLOCKED"),
    }
    fg, bg, text = colors[decision]
    return (
        f'<div style="background:{bg};color:{fg};border:2px solid {fg};'
        f'border-radius:10px;padding:14px 20px;text-align:center;">'
        f'<div style="font-size:28px;font-weight:800;letter-spacing:1px;">{text}</div>'
        f'<div style="font-size:15px;font-weight:600;">Risk Score: {score:.1f} / 100</div>'
        f"</div>"
    )


def main() -> None:
    st.title("LabelFree-RegTest")
    st.caption("Preventing Silent Failures in Compressed Edge AI Models via Label-Free Behavioural Regression Testing")

    manifest = load_manifest()
    if not manifest:
        st.error("No models found in `models/manifest.json`. Run `exp1_train_baseline.py` and `exp2_generate_candidates.py` first.")
        return

    names = [m["name"] for m in manifest]
    path_map = {m["name"]: m["model_path"] for m in manifest}

    with st.sidebar:
        st.header("Configuration")
        old_name = st.selectbox("OLD (Reference) Model", names, index=0)
        new_default = 1 if len(names) > 1 else 0
        new_name = st.selectbox("NEW (Candidate) Model", names, index=new_default)
        probe_limit = st.slider("Unlabelled Probe Pool Size", min_value=200, max_value=2000, value=1000, step=200)
        budget_n = st.slider("Selected Informative Images (N)", min_value=20, max_value=500, value=100, step=20)
        strategy = st.selectbox("Selection Strategy", STRATEGIES, index=STRATEGIES.index("disagreement_balanced"))
        warn_th = st.slider("WARN threshold", 0.0, 60.0, float(DEFAULT_WARN_THRESHOLD), 1.0)
        block_th = st.slider("BLOCK threshold", 10.0, 95.0, float(DEFAULT_BLOCK_THRESHOLD), 1.0)

    probe_x = load_probe_images(limit=probe_limit)
    old_probs = run_model_probs(path_map[old_name], limit=probe_limit)
    new_probs = run_model_probs(path_map[new_name], limit=probe_limit)

    metrics = compute_behavioural_metrics(old_probs, new_probs)
    risk_score, contribs = compute_risk_score(metrics)
    decision = decide_gate(risk_score, warn_threshold=warn_th, block_threshold=block_th)

    # Top summary row
    col_badge, col_m1, col_m2, col_m3, col_m4 = st.columns([1.4, 1, 1, 1, 1])
    with col_badge:
        st.markdown(badge_html(decision, risk_score), unsafe_allow_html=True)
    col_m1.metric("Flip Rate", f"{metrics['flip_rate']*100:.2f}%")
    col_m2.metric("High-Conf Flips", f"{metrics['high_conf_flip_rate']*100:.2f}%")
    col_m3.metric("Mean JSD", f"{metrics['jsd']:.4f}")
    col_m4.metric("Symmetric KL", f"{metrics['sym_kl']:.4f}")

    st.divider()

    # Flipped images gallery
    pred_old = np.argmax(old_probs, axis=1)
    pred_new = np.argmax(new_probs, axis=1)
    per_jsd = js_divergence(old_probs, new_probs)
    flip_idx = np.where(pred_old != pred_new)[0]
    flip_order = flip_idx[np.argsort(-per_jsd[flip_idx])] if len(flip_idx) else np.array([], dtype=int)

    tab_flips, tab_sel, tab_val = st.tabs(
        ["Flipped Images Gallery", "Selected Informative Images", "Validation & Results"]
    )

    with tab_flips:
        st.subheader(f"Predictions Flipped on Unlabelled Probes ({len(flip_idx)} / {len(probe_x)})")
        if len(flip_order) == 0:
            st.info("No prediction flips detected between these two models on the current probe slice.")
        else:
            show_k = min(16, len(flip_order))
            cols = st.columns(8)
            for i in range(show_k):
                idx = int(flip_order[i])
                img = denormalize_image(probe_x[idx])
                caption = (
                    f"{CIFAR10_CLASSES[pred_old[idx]]} → {CIFAR10_CLASSES[pred_new[idx]]}\n"
                    f"JSD {per_jsd[idx]:.2f}"
                )
                with cols[i % 8]:
                    st.image(img, caption=caption, width="stretch")

    with tab_sel:
        sel_idx = select_indices(strategy, old_probs, new_probs, budget=budget_n, seed=SEED)
        sub_metrics = compute_behavioural_metrics(old_probs[sel_idx], new_probs[sel_idx])
        sub_score, _ = compute_risk_score(sub_metrics)
        st.subheader(f"Top Selected Images — `{strategy}` (N = {len(sel_idx)})")
        s1, s2, s3 = st.columns(3)
        s1.metric("Subset Risk Score", f"{sub_score:.1f} / 100", delta=f"{sub_score - risk_score:+.1f} vs full")
        s2.metric("Subset Flip Rate", f"{sub_metrics['flip_rate']*100:.2f}%")
        s3.metric("Subset JSD", f"{sub_metrics['jsd']:.4f}")

        show_k = min(16, len(sel_idx))
        cols = st.columns(8)
        for i in range(show_k):
            idx = int(sel_idx[i])
            img = denormalize_image(probe_x[idx])
            caption = (
                f"{CIFAR10_CLASSES[pred_old[idx]]} → {CIFAR10_CLASSES[pred_new[idx]]}\n"
                f"JSD {per_jsd[idx]:.2f}"
            )
            with cols[i % 8]:
                st.image(img, caption=caption, width="stretch")

        sel_png = RESULTS_DIR / "selection.png"
        if sel_png.exists():
            st.image(str(sel_png), caption="Selection ablation across N = 50, 100, 200, 500 (10 seeds)")

    with tab_val:
        val_png = RESULTS_DIR / "validation.png"
        val_csv = RESULTS_DIR / "validation.csv"
        if val_png.exists():
            st.image(str(val_png), caption="Label-free Risk Score vs. True Accuracy Drop (2,000-image labelled val set)")
        if val_csv.exists():
            st.dataframe(pd.read_csv(val_csv), width="stretch")
        else:
            st.info("Run `exp4_risk_validation.py` to generate validation results.")

        # Risk breakdown bar chart
        st.subheader("Risk Score Component Breakdown")
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(list(contribs.keys()), list(contribs.values()), color="#2a9d8f")
        ax.set_xlabel("Contribution to Risk Score (points out of 100)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
