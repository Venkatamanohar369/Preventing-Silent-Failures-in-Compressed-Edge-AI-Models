"""Informative unlabelled image selection strategies (label-free).

Provides both:
  1. `select_indices`: top-budget triage selection (for inspecting flipped / uncertain images).
  2. `sample_with_importance_weights`: stochastic acquisition-weighted sampling
     (Horvitz-Thompson / Hansen-Hurwitz weights) for unbiased low-variance risk
     estimation across multiple random seeds.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.metrics import entropy, gini_impurity, js_divergence

STRATEGIES = [
    "random",
    "lowest_confidence",
    "gini",
    "entropy",
    "disagreement_balanced",
]


def _acquisition_scores(
    strategy: str, old_probs: np.ndarray, new_probs: np.ndarray
) -> np.ndarray:
    """Compute per-sample informativeness score (higher = more informative)."""
    n = len(old_probs)
    if strategy == "random":
        return np.ones(n, dtype=np.float64)
    if strategy == "lowest_confidence":
        return 1.0 - np.max(old_probs, axis=1).astype(np.float64)
    if strategy == "gini":
        return gini_impurity(old_probs)
    if strategy == "entropy":
        return entropy(old_probs)
    if strategy == "disagreement_balanced":
        pred_old = np.argmax(old_probs, axis=1)
        pred_new = np.argmax(new_probs, axis=1)
        conf_old = np.max(old_probs, axis=1)
        jsd = js_divergence(old_probs, new_probs)
        flip = (pred_old != pred_new).astype(np.float64)
        return jsd + 0.5 * flip * conf_old
    raise ValueError(f"Unknown selection strategy: {strategy}. Choose from {STRATEGIES}")


def _select_class_balanced_by_score(
    scores: np.ndarray, pred_classes: np.ndarray, budget: int, num_classes: int
) -> np.ndarray:
    """Pick top-scoring items per predicted class to ensure balanced coverage."""
    n = len(scores)
    budget = min(budget, n)
    base_quota = budget // num_classes
    remainder = budget % num_classes

    selected: List[int] = []
    selected_mask = np.zeros(n, dtype=bool)

    for c in range(num_classes):
        cls_idx = np.where(pred_classes == c)[0]
        if len(cls_idx) == 0:
            continue
        order = cls_idx[np.argsort(-scores[cls_idx])]
        quota = base_quota + (1 if c < remainder else 0)
        take = order[:quota]
        selected.extend(take.tolist())
        selected_mask[take] = True

    if len(selected) < budget:
        remaining = np.where(~selected_mask)[0]
        order = remaining[np.argsort(-scores[remaining])]
        selected.extend(order[: budget - len(selected)].tolist())

    return np.array(selected[:budget], dtype=np.int64)


def select_indices(
    strategy: str,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    budget: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic top-budget selection for developer triage / dashboard inspection."""
    n, num_classes = old_probs.shape
    budget = min(budget, n)
    rng = np.random.default_rng(seed)

    if strategy == "random":
        return rng.choice(n, size=budget, replace=False).astype(np.int64)

    jitter = rng.uniform(0.0, 1e-6, size=n)
    scores = _acquisition_scores(strategy, old_probs, new_probs) + jitter

    if strategy == "disagreement_balanced":
        pred_old = np.argmax(old_probs, axis=1)
        return _select_class_balanced_by_score(scores, pred_old, budget, num_classes)

    return np.argsort(-scores)[:budget].astype(np.int64)


def sample_with_importance_weights(
    strategy: str,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    budget: int,
    seed: int = 42,
    defensive_alpha: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `budget` images stochastically according to `strategy` and return
    (selected_indices, importance_weights) for unbiased full-pool risk estimation.

    Uses defensive mixture sampling:
        q_i = (1 - alpha) * normalized_score_i + alpha * uniform_i
    so every image has positive inclusion probability and weights w_i = 1 / q_i
    yield an unbiased Hansen-Hurwitz estimator with reduced variance when scores
    correlate with disagreement.

    For `disagreement_balanced`, sampling is additionally stratified proportionally
    across OLD predicted classes (with stratum-size weights) so every class is
    represented even at small budgets (N = 50).
    """
    n, num_classes = old_probs.shape
    rng = np.random.default_rng(seed)

    if strategy == "random":
        idx = rng.choice(n, size=min(budget, n), replace=False).astype(np.int64)
        weights = np.ones(len(idx), dtype=np.float64)
        return idx, weights

    raw_scores = _acquisition_scores(strategy, old_probs, new_probs)

    if strategy != "disagreement_balanced":
        s_sum = float(np.sum(raw_scores))
        p_score = raw_scores / s_sum if s_sum > 1e-12 else np.full(n, 1.0 / n)
        q = (1.0 - defensive_alpha) * p_score + defensive_alpha * (1.0 / n)
        q /= np.sum(q)
        idx = rng.choice(n, size=budget, replace=True, p=q).astype(np.int64)
        weights = 1.0 / (n * q[idx])
        return idx, weights

    # Proposed: class-balanced stratified importance sampling
    pred_old = np.argmax(old_probs, axis=1)
    present_classes = [c for c in range(num_classes) if np.any(pred_old == c)]
    n_present = len(present_classes)
    base_k = budget // max(n_present, 1)
    rem = budget % max(n_present, 1)

    sel_list: List[int] = []
    wt_list: List[float] = []

    for rank, c in enumerate(present_classes):
        cls_idx = np.where(pred_old == c)[0]
        k_c = base_k + (1 if rank < rem else 0)
        if k_c == 0:
            continue
        n_c = len(cls_idx)
        cls_scores = raw_scores[cls_idx]
        s_sum = float(np.sum(cls_scores))
        p_score = cls_scores / s_sum if s_sum > 1e-12 else np.full(n_c, 1.0 / n_c)
        q_c = (1.0 - defensive_alpha) * p_score + defensive_alpha * (1.0 / n_c)
        q_c /= np.sum(q_c)

        chosen_local = rng.choice(n_c, size=k_c, replace=True, p=q_c)
        chosen_global = cls_idx[chosen_local]
        # Stratum contribution: (N_c / N) * (1 / (k_c * q_c))
        w_c = (n_c / float(n)) / (k_c * q_c[chosen_local])
        sel_list.extend(chosen_global.tolist())
        wt_list.extend(w_c.tolist())

    return np.array(sel_list, dtype=np.int64), np.array(wt_list, dtype=np.float64)
