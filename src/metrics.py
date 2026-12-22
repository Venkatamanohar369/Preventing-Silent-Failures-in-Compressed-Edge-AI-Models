"""Label-free behavioural regression metrics (and separate validation-only helpers)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.config import HIGH_CONF_THRESHOLD

EPS = 1e-12


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    return p / np.sum(p, axis=1, keepdims=True)


def entropy(probs: np.ndarray) -> np.ndarray:
    """Row-wise Shannon entropy (natural log)."""
    p = _clip_probs(probs)
    return -np.sum(p * np.log(p), axis=1)


def gini_impurity(probs: np.ndarray) -> np.ndarray:
    """Row-wise Gini impurity (DeepGini style): 1 - sum(p_i^2)."""
    p = _clip_probs(probs)
    return 1.0 - np.sum(p * p, axis=1)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise KL(p || q) using natural log."""
    p = _clip_probs(p)
    q = _clip_probs(q)
    return np.sum(p * (np.log(p) - np.log(q)), axis=1)


def symmetric_kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise symmetric KL: 0.5 * (KL(p||q) + KL(q||p))."""
    return 0.5 * (kl_divergence(p, q) + kl_divergence(q, p))


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (base 2, bounded in [0, 1])."""
    p = _clip_probs(p)
    q = _clip_probs(q)
    m = 0.5 * (p + q)
    # Divide natural-log JSD by ln(2) to bound in [0, 1]
    jsd_nat = 0.5 * (kl_divergence(p, m) + kl_divergence(q, m))
    return np.clip(jsd_nat / np.log(2.0), 0.0, 1.0)


def class_distribution_tvd(pred_old: np.ndarray, pred_new: np.ndarray, num_classes: int = 10) -> float:
    """Total Variation Distance between OLD and NEW predicted class histograms."""
    h_old = np.bincount(pred_old, minlength=num_classes).astype(np.float64)
    h_new = np.bincount(pred_new, minlength=num_classes).astype(np.float64)
    h_old /= max(h_old.sum(), 1.0)
    h_new /= max(h_new.sum(), 1.0)
    return float(0.5 * np.sum(np.abs(h_old - h_new)))


def compute_behavioural_metrics(
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    high_conf_threshold: float = HIGH_CONF_THRESHOLD,
) -> Dict[str, float]:
    """Compute label-free behavioural regression metrics comparing OLD and NEW models.

    This function NEVER takes ground-truth labels.
    """
    p_old = _clip_probs(old_probs)
    p_new = _clip_probs(new_probs)
    num_classes = p_old.shape[1]

    pred_old = np.argmax(p_old, axis=1)
    pred_new = np.argmax(p_new, axis=1)
    conf_old = np.max(p_old, axis=1)
    conf_new = np.max(p_new, axis=1)

    flips = pred_old != pred_new
    high_conf_mask = conf_old >= high_conf_threshold
    high_conf_flips = flips & high_conf_mask

    per_jsd = js_divergence(p_old, p_new)
    per_sym_kl = symmetric_kl(p_old, p_new)

    # Cosine distance between probability vectors
    dot = np.sum(p_old * p_new, axis=1)
    denom = np.linalg.norm(p_old, axis=1) * np.linalg.norm(p_new, axis=1) + EPS
    cosine_dist = float(np.mean(1.0 - np.clip(dot / denom, -1.0, 1.0)))

    return {
        "n_samples": float(len(pred_old)),
        "flip_rate": float(np.mean(flips)),
        "high_conf_flip_rate": float(np.sum(high_conf_flips) / max(np.sum(high_conf_mask), 1)),
        "high_conf_flip_fraction_total": float(np.mean(high_conf_flips)),
        "jsd": float(np.mean(per_jsd)),
        "sym_kl": float(np.mean(per_sym_kl)),
        "conf_shift": float(np.mean(np.abs(conf_new - conf_old))),
        "signed_conf_shift": float(np.mean(conf_new - conf_old)),
        "class_dist_shift": class_distribution_tvd(pred_old, pred_new, num_classes=num_classes),
        "cosine_dist": cosine_dist,
        "old_mean_conf": float(np.mean(conf_old)),
        "new_mean_conf": float(np.mean(conf_new)),
    }


def compute_labelled_metrics(
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, float]:
    """Validation-ONLY helper: compare true accuracy drop and negative/positive flips.

    Do NOT call this inside the label-free testing tool.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_old = np.argmax(old_probs, axis=1)
    pred_new = np.argmax(new_probs, axis=1)

    old_correct = pred_old == y_true
    new_correct = pred_new == y_true

    old_acc = float(np.mean(old_correct))
    new_acc = float(np.mean(new_correct))
    neg_flips = int(np.sum(old_correct & ~new_correct))
    pos_flips = int(np.sum(~old_correct & new_correct))

    return {
        "old_acc": old_acc,
        "new_acc": new_acc,
        "acc_drop": old_acc - new_acc,
        "negative_flips": float(neg_flips),
        "negative_flip_rate": float(neg_flips / max(len(y_true), 1)),
        "positive_flips": float(pos_flips),
        "positive_flip_rate": float(pos_flips / max(len(y_true), 1)),
    }
