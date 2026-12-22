"""Composite 0-100 risk score and PASS / WARN / BLOCK release gate."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.config import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_WARN_THRESHOLD,
    RISK_SCALES,
    RISK_WEIGHTS,
)


def compute_risk_score(
    metrics: Dict[str, float],
    scales: Dict[str, float] = RISK_SCALES,
    weights: Dict[str, float] = RISK_WEIGHTS,
) -> Tuple[float, Dict[str, float]]:
    """Combine label-free behavioural metrics into a risk score in [0, 100].

    Returns (total_score, per_component_contributions).
    """
    contributions: Dict[str, float] = {}
    total = 0.0
    for name, weight in weights.items():
        raw = float(metrics.get(name, 0.0))
        scale = float(scales[name])
        normalized = float(np.clip(raw / scale, 0.0, 1.0))
        contrib = 100.0 * weight * normalized
        contributions[name] = contrib
        total += contrib
    return float(np.clip(total, 0.0, 100.0)), contributions


def decide_gate(
    risk_score: float,
    warn_threshold: float = DEFAULT_WARN_THRESHOLD,
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
) -> str:
    """Map a risk score in [0, 100] to PASS, WARN, or BLOCK."""
    if risk_score >= block_threshold:
        return "BLOCK"
    if risk_score >= warn_threshold:
        return "WARN"
    return "PASS"


def evaluate_release(
    metrics: Dict[str, float],
    warn_threshold: float = DEFAULT_WARN_THRESHOLD,
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
) -> Dict[str, object]:
    """Return full release-gate evaluation dictionary."""
    score, contributions = compute_risk_score(metrics)
    decision = decide_gate(score, warn_threshold=warn_threshold, block_threshold=block_threshold)
    return {
        "risk_score": score,
        "decision": decision,
        "warn_threshold": warn_threshold,
        "block_threshold": block_threshold,
        "contributions": contributions,
        "metrics": metrics,
    }
