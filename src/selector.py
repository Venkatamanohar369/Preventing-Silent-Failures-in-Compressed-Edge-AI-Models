"""Informative unlabelled image selection strategies (label-free)."""

from __future__ import annotations

from typing import List

import numpy as np

from src.metrics import entropy, gini_impurity, js_divergence

STRATEGIES = [
    "random",
    "lowest_confidence",
    "gini",
    "entropy",
    "disagreement_balanced",
]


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

    # Backfill if some classes had fewer than their quota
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
    """Select `budget` unlabelled sample indices using the named strategy.

    Strategies:
    - random: uniform random sampling (baseline)
    - lowest_confidence: lowest max probability of OLD model (single-model)
    - gini: highest Gini impurity / DeepGini of OLD model (single-model)
    - entropy: highest Shannon entropy of OLD model (single-model)
    - disagreement_balanced (PROPOSED): highest OLD-vs-NEW disagreement
      (JSD + confidence-weighted flip bonus), balanced across OLD predicted classes.
    """
    n, num_classes = old_probs.shape
    budget = min(budget, n)
    rng = np.random.default_rng(seed)

    if strategy == "random":
        return rng.choice(n, size=budget, replace=False).astype(np.int64)

    # Small random jitter breaks ties reproducibly across seeds
    jitter = rng.uniform(0.0, 1e-6, size=n)

    if strategy == "lowest_confidence":
        scores = (1.0 - np.max(old_probs, axis=1)) + jitter
        return np.argsort(-scores)[:budget].astype(np.int64)

    if strategy == "gini":
        scores = gini_impurity(old_probs) + jitter
        return np.argsort(-scores)[:budget].astype(np.int64)

    if strategy == "entropy":
        scores = entropy(old_probs) + jitter
        return np.argsort(-scores)[:budget].astype(np.int64)

    if strategy == "disagreement_balanced":
        pred_old = np.argmax(old_probs, axis=1)
        pred_new = np.argmax(new_probs, axis=1)
        conf_old = np.max(old_probs, axis=1)
        jsd = js_divergence(old_probs, new_probs)
        flip = (pred_old != pred_new).astype(np.float64)
        # Prioritize samples that disagree strongly and where OLD was confident
        scores = jsd + 0.5 * flip * conf_old + jitter
        return _select_class_balanced_by_score(scores, pred_old, budget, num_classes)

    raise ValueError(f"Unknown selection strategy: {strategy}. Choose from {STRATEGIES}")
