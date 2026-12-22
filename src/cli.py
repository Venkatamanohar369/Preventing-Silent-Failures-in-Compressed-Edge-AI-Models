"""Command-line release gate for LabelFree-RegTest.

Compares an OLD and a NEW model on the same unlabelled images, prints
PASS, WARN, or BLOCKED with the 0-100 risk score, optionally writes a JSON
report, and exits non-zero (exit code 2) when BLOCKED.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.config import DEFAULT_BLOCK_THRESHOLD, DEFAULT_WARN_THRESHOLD, SEED
from src.data import create_or_load_splits, get_cifar10_datasets, load_array_split
from src.inference import ModelRunner
from src.metrics import compute_behavioural_metrics
from src.risk import evaluate_release
from src.selector import STRATEGIES, select_indices


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="labelfree-regtest",
        description="Label-free behavioural regression gate for edge AI models.",
    )
    parser.add_argument("--old", required=True, help="Path to OLD model (.pt, .onnx, or OpenVINO .xml).")
    parser.add_argument("--new", required=True, help="Path to NEW model (.pt, .onnx, or OpenVINO .xml).")
    parser.add_argument(
        "--images",
        type=int,
        default=1000,
        help="Number of unlabelled CIFAR-10 probe images to use (default: 1000, 0 = full 8000 pool).",
    )
    parser.add_argument(
        "--select",
        type=int,
        default=0,
        help="Optional informative subset size N to report alongside full probe (e.g., 200).",
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="disagreement_balanced",
        help="Selection strategy when --select > 0 (default: disagreement_balanced).",
    )
    parser.add_argument("--warn-threshold", type=float, default=DEFAULT_WARN_THRESHOLD)
    parser.add_argument("--block-threshold", type=float, default=DEFAULT_BLOCK_THRESHOLD)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=str, default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--input-npy",
        type=str,
        default=None,
        help="Optional path to a custom unlabelled float32 NCHW .npy image array (no CIFAR-10 download).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    if args.input_npy:
        probe_x = np.load(args.input_npy).astype(np.float32)
        if args.images > 0:
            probe_x = probe_x[: args.images]
    else:
        splits = create_or_load_splits(seed=args.seed, force=False)
        _, _, test_eval = get_cifar10_datasets(download=True)
        idx = splits["test_unlabelled_idx"]
        if args.images > 0:
            idx = idx[: args.images]
        # STRICT LABEL-FREE CONTRACT
        probe_x, _ = load_array_split(test_eval, idx, include_labels=False)

    old_runner = ModelRunner(args.old)
    new_runner = ModelRunner(args.new)
    old_probs = old_runner.predict_proba(probe_x)
    new_probs = new_runner.predict_proba(probe_x)

    metrics = compute_behavioural_metrics(old_probs, new_probs)
    result = evaluate_release(
        metrics,
        warn_threshold=args.warn_threshold,
        block_threshold=args.block_threshold,
    )

    if args.select > 0:
        sub_idx = select_indices(args.strategy, old_probs, new_probs, budget=args.select, seed=args.seed)
        sub_metrics = compute_behavioural_metrics(old_probs[sub_idx], new_probs[sub_idx])
        sub_eval = evaluate_release(
            sub_metrics,
            warn_threshold=args.warn_threshold,
            block_threshold=args.block_threshold,
        )
        result["selected_subset"] = {
            "strategy": args.strategy,
            "n_selected": int(len(sub_idx)),
            "risk_score": sub_eval["risk_score"],
            "decision": sub_eval["decision"],
            "flip_rate": sub_metrics["flip_rate"],
            "jsd": sub_metrics["jsd"],
        }

    elapsed = time.perf_counter() - t0
    result["old_model"] = str(args.old)
    result["new_model"] = str(args.new)
    result["n_probe_images"] = int(len(probe_x))
    result["runtime_sec"] = round(elapsed, 3)

    decision = str(result["decision"])
    label = "BLOCKED" if decision == "BLOCK" else decision
    print(f"=== LabelFree-RegTest Gate: {label} ===")
    print(f"OLD model : {args.old}")
    print(f"NEW model : {args.new}")
    print(f"Probes    : {len(probe_x)} unlabelled images ({elapsed:.2f}s)")
    print(f"Risk Score: {result['risk_score']:.2f} / 100  (WARN>={args.warn_threshold}, BLOCK>={args.block_threshold})")
    print(
        f"Metrics   : flip_rate={metrics['flip_rate']*100:.2f}% | "
        f"high_conf_flip={metrics['high_conf_flip_rate']*100:.2f}% | "
        f"jsd={metrics['jsd']:.4f} | sym_kl={metrics['sym_kl']:.4f} | "
        f"conf_shift={metrics['conf_shift']:.4f} | class_tvd={metrics['class_dist_shift']:.4f}"
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Report    : {out_path}")

    return 2 if decision == "BLOCK" else 0


if __name__ == "__main__":
    sys.exit(main())
