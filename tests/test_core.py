"""Unit and synthetic end-to-end tests for LabelFree-RegTest (no CIFAR-10 download)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.cli import main as cli_main
from src.metrics import (
    class_distribution_tvd,
    compute_behavioural_metrics,
    compute_labelled_metrics,
    entropy,
    gini_impurity,
    js_divergence,
    symmetric_kl,
)
from src.models import CompactCNN, save_pytorch_model
from src.risk import compute_risk_score, decide_gate, evaluate_release
from src.selector import STRATEGIES, select_indices


def test_metrics_identical_distributions_are_zero():
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    m = compute_behavioural_metrics(probs, probs)
    assert m["flip_rate"] == pytest.approx(0.0)
    assert m["high_conf_flip_rate"] == pytest.approx(0.0)
    assert m["jsd"] == pytest.approx(0.0, abs=1e-9)
    assert m["sym_kl"] == pytest.approx(0.0, abs=1e-9)
    assert m["conf_shift"] == pytest.approx(0.0, abs=1e-9)
    assert m["class_dist_shift"] == pytest.approx(0.0, abs=1e-9)
    assert m["cosine_dist"] == pytest.approx(0.0, abs=1e-9)


def test_metrics_detect_flips_and_bounds():
    old_p = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    new_p = np.array([[0.05, 0.9, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    m = compute_behavioural_metrics(old_p, new_p, high_conf_threshold=0.7)
    assert m["flip_rate"] == pytest.approx(1.0 / 3.0)
    assert m["high_conf_flip_rate"] == pytest.approx(1.0 / 3.0)
    jsd_vals = js_divergence(old_p, new_p)
    assert np.all((jsd_vals >= 0.0) & (jsd_vals <= 1.0))
    assert np.all(symmetric_kl(old_p, new_p) >= 0.0)
    assert class_distribution_tvd(np.argmax(old_p, 1), np.argmax(new_p, 1), num_classes=3) == pytest.approx(1.0 / 3.0)


def test_entropy_and_gini_ordering():
    sharp = np.array([[0.98, 0.01, 0.01]])
    flat = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert entropy(flat)[0] > entropy(sharp)[0]
    assert gini_impurity(flat)[0] > gini_impurity(sharp)[0]


def test_labelled_metrics_negative_flips():
    y_true = np.array([0, 1, 2, 0])
    old_p = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.0, 0.1, 0.9], [0.1, 0.9, 0.0]])
    new_p = np.array([[0.1, 0.9, 0.0], [0.1, 0.9, 0.0], [0.0, 0.1, 0.9], [0.9, 0.1, 0.0]])
    lbl = compute_labelled_metrics(old_p, new_p, y_true)
    assert lbl["old_acc"] == pytest.approx(0.75)
    assert lbl["new_acc"] == pytest.approx(0.75)
    assert lbl["acc_drop"] == pytest.approx(0.0)
    assert lbl["negative_flips"] == pytest.approx(1.0)
    assert lbl["positive_flips"] == pytest.approx(1.0)


def test_selectors_return_unique_indices_and_respect_budget():
    rng = np.random.default_rng(7)
    old_p = rng.dirichlet(np.ones(10), size=200)
    new_p = rng.dirichlet(np.ones(10), size=200)
    for strategy in STRATEGIES:
        idx = select_indices(strategy, old_p, new_p, budget=40, seed=0)
        assert len(idx) == 40
        assert len(np.unique(idx)) == 40
        assert np.all((idx >= 0) & (idx < 200))


def test_disagreement_balanced_prioritizes_flips_and_covers_classes():
    rng = np.random.default_rng(0)
    old_p = np.full((100, 10), 0.01)
    for i in range(100):
        old_p[i, i % 10] = 0.91
    new_p = old_p.copy()
    # Inject one strong flip per class
    for c in range(10):
        new_p[c, c] = 0.05
        new_p[c, (c + 1) % 10] = 0.90
        new_p[c] /= new_p[c].sum()

    idx = select_indices("disagreement_balanced", old_p, new_p, budget=10, seed=42)
    assert set(idx.tolist()) == set(range(10))


def test_risk_score_bounds_and_gate_decisions():
    zero_score, _ = compute_risk_score(
        {
            "flip_rate": 0.0,
            "high_conf_flip_rate": 0.0,
            "jsd": 0.0,
            "sym_kl": 0.0,
            "conf_shift": 0.0,
            "class_dist_shift": 0.0,
        }
    )
    high_score, _ = compute_risk_score(
        {
            "flip_rate": 1.0,
            "high_conf_flip_rate": 1.0,
            "jsd": 1.0,
            "sym_kl": 10.0,
            "conf_shift": 1.0,
            "class_dist_shift": 1.0,
        }
    )
    assert zero_score == pytest.approx(0.0)
    assert high_score == pytest.approx(100.0)
    assert decide_gate(5.0, warn_threshold=24.15, block_threshold=24.59) == "PASS"
    assert decide_gate(24.3, warn_threshold=24.15, block_threshold=24.59) == "WARN"
    assert decide_gate(50.0, warn_threshold=24.15, block_threshold=24.59) == "BLOCK"

    ev = evaluate_release({"flip_rate": 0.0, "high_conf_flip_rate": 0.0, "jsd": 0.0, "sym_kl": 0.0, "conf_shift": 0.0, "class_dist_shift": 0.0})
    assert ev["decision"] == "PASS"


def test_end_to_end_cli_synthetic_pass_and_block(tmp_path):
    torch.manual_seed(0)
    old_model = CompactCNN(num_classes=10)
    old_model.eval()

    # Corrupted NEW model: strongly shifted classifier bias -> guaranteed high flip rate
    bad_model = CompactCNN(num_classes=10)
    bad_model.load_state_dict(old_model.state_dict())
    bias = torch.zeros(10)
    bias[0] = 25.0
    bad_model.logit_bias.copy_(bias)
    bad_model.eval()

    old_path = tmp_path / "old.pt"
    bad_path = tmp_path / "bad.pt"
    npy_path = tmp_path / "probes.npy"
    save_pytorch_model(old_model, old_path)
    save_pytorch_model(bad_model, bad_path)

    rng = np.random.default_rng(1)
    np.save(npy_path, rng.standard_normal((32, 3, 32, 32)).astype(np.float32))

    # Same model vs itself -> PASS (exit code 0)
    rc_pass = cli_main(["--old", str(old_path), "--new", str(old_path), "--input-npy", str(npy_path), "--images", "32"])
    assert rc_pass == 0

    # Corrupted model -> BLOCK (exit code 2)
    rc_block = cli_main(
        [
            "--old",
            str(old_path),
            "--new",
            str(bad_path),
            "--input-npy",
            str(npy_path),
            "--images",
            "32",
            "--select",
            "10",
        ]
    )
    assert rc_block == 2
