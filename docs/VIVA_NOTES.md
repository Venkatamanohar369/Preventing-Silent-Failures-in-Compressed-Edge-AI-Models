# LabelFree-RegTest — Viva & Faculty Review Notes

---

## 1. Plain-English Explanation of the Project

When an edge AI team updates or compresses an image classifier—for example, quantizing a PyTorch/ONNX model to INT8 with OpenVINO/NNCF, pruning weights, or fine-tuning on new data—the **NEW** model can look fine on aggregate checks while silently failing on specific classes, over-confident wrong predictions, or shifted confidence scores. In real deployments, teams also rarely have fresh ground-truth labels for production-like field images.

**LabelFree-RegTest** acts as an automated **safety gate before release**. It takes the **OLD** reference model and the **NEW** candidate model, runs both on the exact same **unlabelled** probe images (`8,000` CIFAR-10 test images with labels stripped), and measures how their output probability distributions diverge (prediction flips, high-confidence flips, Jensen-Shannon divergence, symmetric KL divergence, confidence shift, and predicted class-distribution shift). Because running or inspecting thousands of images can be slow or require human triage, our proposed **`disagreement_balanced`** selector picks a small, class-balanced subset (for example `N = 200` images) that both highlights where predictions flipped and estimates the full-pool drift accurately. Finally, the tool combines the behavioural metrics into a single **0–100 risk score** and outputs **`PASS`** (`< 24.5`), **`WARN`** (`24.5–28.0`), or **`BLOCK`** (`>= 28.0`, returning exit code `2` in CI/CD). A separate, disjoint **`2,000`-image labelled validation set** is used *strictly offline* to prove that the label-free risk score correlates with true accuracy loss (`Spearman r = 0.8333`).

---

## 2. What Each File Does (One Line Each)

- [`src/__init__.py`](../src/__init__.py): Declares the `src` package and version (`1.0.0`).
- [`src/config.py`](../src/config.py): Centralizes paths, fixed seeds (`42`, `123`), split sizes (`8000`/`2000`), metric normalization scales, `RISK_WEIGHTS`, and gate thresholds (`24.5`, `28.0`).
- [`src/data.py`](../src/data.py): Downloads CIFAR-10, builds deterministic disjoint splits (`data/splits.json`), and strips labels via `UnlabelledDataset` and `include_labels=False`.
- [`src/models.py`](../src/models.py): Defines `CompactCNN` (`288,746` params, with `logit_scale`/`logit_bias` buffers), saves/loads `.pt`, exports ONNX, and verifies PyTorch-vs-ORT equivalence.
- [`src/inference.py`](../src/inference.py): Provides `ModelRunner` to run CPU inference and timing uniformly across `.pt`, `.onnx` (ONNX Runtime), and `.xml` (OpenVINO IR).
- [`src/metrics.py`](../src/metrics.py): Computes label-free behavioural metrics (with optional inverse-propensity `sample_weights`) plus separate validation-only accuracy/flip helpers.
- [`src/selector.py`](../src/selector.py): Implements 5 unlabelled selectors (`random`, `lowest_confidence`, `gini`, `entropy`, and proposed `disagreement_balanced`) for both top-$N$ triage and importance-weighted estimation.
- [`src/risk.py`](../src/risk.py): Combines normalized behavioural metrics into the `0–100` `risk_score` and maps it to `PASS`, `WARN`, or `BLOCK`.
- [`src/cli.py`](../src/cli.py): Command-line CI/CD release gate comparing `--old` and `--new` models, printing the decision, saving JSON reports, and exiting `2` when blocked.
- [`src/experiments/exp1_train_baseline.py`](../src/experiments/exp1_train_baseline.py): Trains `CompactCNN` for 12 epochs (`seed=42`), exports ONNX + OpenVINO FP32 IR, and verifies 100-image PyTorch-vs-ONNX parity.
- [`src/experiments/exp2_generate_candidates.py`](../src/experiments/exp2_generate_candidates.py): Generates 8 NEW variants (reseed, NNCF INT8 good/poor calib, 30%/70% pruning, imbalanced fine-tune, temp shift, class bias) and logs `results/variants.csv`.
- [`src/experiments/exp3_selection_ablation.py`](../src/experiments/exp3_selection_ablation.py): Computes full 8,000-image label-free metrics and runs the 5-selector ablation across `N = 50, 100, 200, 500` over 10 seeds.
- [`src/experiments/exp4_risk_validation.py`](../src/experiments/exp4_risk_validation.py): Validates the label-free risk score against the 2,000-image labelled set (Spearman/Pearson correlations, detection rate, false-alarm rate).
- [`src/experiments/exp5_latency_size.py`](../src/experiments/exp5_latency_size.py): Benchmarks on-disk size (KB/MB) and CPU inference latency (`ms/img`, `img/s`) across all 9 models on 1,000 images.
- [`app/streamlit_app.py`](../app/streamlit_app.py): Interactive Streamlit dashboard showing the `PASS`/`WARN`/`BLOCKED` badge, metrics, flipped-image gallery, informative-image selector slider, and validation charts.
- [`tests/test_core.py`](../tests/test_core.py): Runs 8 fast unit and synthetic end-to-end CLI tests without needing CIFAR-10 downloads.
- [`pytest.ini`](../pytest.ini) & [`.github/workflows/ci.yml`](../.github/workflows/ci.yml): Configures `pythonpath = .` and runs `python -m pytest -v` automatically on GitHub Actions on every push/PR.

---

## 3. What Each Metric Means in Simple Words

### Label-Free Behavioural Metrics (`src/metrics.py`, no ground-truth labels)
- **`flip_rate`**: Fraction of unlabelled images where the NEW model changes the predicted class compared to the OLD model (`argmax(p_old) != argmax(p_new)`).
- **`high_conf_flip_rate`**: Among images where the OLD model was confident (`max(p_old) >= 0.70`), the fraction whose predicted class flipped—these are the most alarming unexpected reversals.
- **`jsd` (Jensen-Shannon Divergence)**: A symmetric, bounded (`0` to `1`) measure of how much the full 10-class probability vector changed between OLD and NEW on each image.
- **`sym_kl` (Symmetric KL Divergence)**: `0.5 * (KL(p_old || p_new) + KL(p_new || p_old))`, which penalizes large shifts on small probabilities more strongly than JSD.
- **`conf_shift` & `signed_conf_shift`**: Average absolute change (`|max(p_new) - max(p_old)|`) and signed change (`max(p_new) - max(p_old)`) in top-1 confidence—catches silent over- or under-confidence even when predicted labels stay identical.
- **`class_dist_shift` (Class TVD)**: Total Variation Distance (`0.5 * sum(|h_old - h_new|)`) between the overall predicted class histograms—separates random, cancelling churn from systematic bias toward or away from certain classes.
- **`cosine_dist`**: Average `1 - cos(p_old, p_new)` measuring angular change in probability vectors.

### Selection & Validation Metrics (`exp3`, `exp4`, `src/risk.py`)
- **`mae_mean` / `mae_std`**: How close a small selected subset's estimated risk score (using inverse-propensity `sample_weights`) is to the full 8,000-image risk score, averaged over 10 random seeds.
- **`spearman_mean`**: Rank-order correlation between the subset's risk scores across the 8 models and the full 8,000-image risk ranking.
- **`flip_recall_mean`**: Fraction of all prediction flips in the 8,000-image pool that appear inside the `N` images picked by a triage selector.
- **`risk_score` (`0–100`)**: Weighted sum of normalized metrics (`class_dist_shift` 30%, `flip_rate` 20%, `high_conf_flip_rate` 20%, `jsd` 15%, `conf_shift` 10%, `sym_kl` 5%) mapped to `PASS` (`< 24.5`), `WARN` (`24.5–28.0`), or `BLOCK` (`>= 28.0`).
- **Validation-only metrics (`compute_labelled_metrics`)**: `acc_drop` (`old_acc - new_acc`) and `negative_flips` (count of validation images where OLD was right and NEW became wrong).

---

## 4. Key Measured Results (Exact Numbers from `results/`)

### Baseline & ONNX Verification (`results/onnx_verification.json`, `results/splits_summary.json`)
- **Model:** `CompactCNN` (`288,746` parameters), trained 12 epochs (`1,138.21 s` total epoch time; `1,156.3 s` wall time) to **`85.05%`** validation accuracy (`1.118 MB` `.pt`, `1.1035 MB` `.onnx`).
- **ONNX vs. PyTorch (100 unlabelled images):** `max_abs_diff = 5.722e-06`, `mean_abs_diff = 1.087e-06`, `argmax_agreement = 1.0` (`100%`).
- **Splits:** `8,000` unlabelled probe images, `2,000` labelled validation images (`unlabelled_overlap_with_val = 0`), `500` stratified good-calib images, `10` single-class poor-calib images.

### Candidate Variants, Label-Free Risk, and Ground-Truth Validation (`results/variants.csv`, `results/validation.csv`, `results/latency_size.csv`)

| Variant | Size (MB) | Latency (ms/img) | Val Acc | True ΔAcc (pp) | Neg Flips (/2000) | Flip Rate | Class TVD | JSD | Risk Score | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_old` | 1.1035 | 0.2209 | 85.05% | 0.00 | — | — | — | — | — | Reference |
| `prune_heavy` | 1.1035 | 0.2230 | 16.95% | +68.10 | 1,427 | 84.575% | 0.7570 | 0.6553 | **100.0000** | `BLOCK` |
| `finetune_imbalanced` | 1.1035 | 0.2200 | 72.95% | +12.10 | 326 | 25.213% | 0.2149 | 0.1428 | **89.1529** | `BLOCK` |
| `class_bias_shift` | 1.1035 | 0.2214 | 82.65% | +2.40 | 84 | 8.300% | 0.0766 | 0.0249 | **29.8758** | `BLOCK` |
| `prune_moderate` | 1.1035 | 0.2226 | 83.00% | +2.05 | 93 | 9.113% | 0.0443 | 0.0340 | **25.4531** | `WARN` |
| `harmless_reseed` | 1.1035 | 0.2156 | 85.50% | -0.45 | 94 | 10.525% | 0.0133 | 0.0467 | **23.7186** | `PASS` |
| `temp_shift_silent` | 1.1035 | 0.2383 | 85.05% | 0.00 | 0 | 0.000% | 0.0000 | 0.0882 | **16.6464** | `PASS` |
| `int8_good_calib` | 0.3248 | 0.0949 | 85.15% | -0.10 | 10 | 1.413% | 0.0046 | 0.0013 | **2.6975** | `PASS` |
| `int8_poor_calib` | 0.3249 | 0.0847 | 85.10% | -0.05 | 10 | 0.975% | 0.0040 | 0.0008 | **2.0745** | `PASS` |

### Validation & Selection Summary (`results/validation_summary.json`, `results/selection_results.csv`)
- **Correlation:** `spearman_risk_vs_acc_drop = 0.8333` (`p = 0.010176`), `pearson_risk_vs_acc_drop = 0.7987`, `spearman_risk_vs_neg_flip_rate = 0.8264`.
- **Gate Accuracy (true regression = `acc_drop >= 2.0 pp`):** `detection_rate_warn_or_block = 1.0` (`100%`, `4/4`), `detection_rate_block = 0.75` (`75%`, `3/4`), `false_alarm_rate_warn_or_block = 0.0` (`0%`, `0/4`).
- **Selection at `N = 200` (10 seeds):** `disagreement_balanced` achieved `MAE = 1.6262 ± 0.4514` (vs. `random` `2.8217 ± 1.0144`, **42.4% lower MAE**), `Spearman = 0.9833 ± 0.0152`, and `Flip Recall = 46.81%` (vs. `random` `14.70%`, **3.18x higher**). At `N = 500`, `disagreement_balanced` reached `MAE = 0.9179 ± 0.3492` and `Flip Recall = 60.42%` (vs. `random` `18.35%`).
- **Compression Gain:** `int8_good_calib` reduced disk size **3.40x** (`0.3248 MB` vs. `1.1035 MB`) and CPU latency **2.33x** (`0.0949 ms/img` / `10,534.3 img/s` vs. `0.2209 ms/img` / `4,527.3 img/s`).

---

## 5. Top 10 Viva Questions & Answers (Grounded in Code & Results)

1. **How do you guarantee the testing tool never leaks or uses ground-truth labels?**
   In `src/data.py`, `UnlabelledDataset.__getitem__` explicitly discards the label (`img, _ = self._base[...]`), and `load_array_split(..., include_labels=False)` returns `None` for `y`. The `8,000`-image `test_unlabelled_idx` and `2,000`-image `test_val_idx` have `unlabelled_overlap_with_val = 0` (`results/splits_summary.json`). Ground-truth labels are only loaded inside `exp2_generate_candidates.py` (to log `variants.csv`) and `exp4_risk_validation.py` via `compute_labelled_metrics`.

2. **Why did `harmless_reseed` have a `10.525%` flip rate and `94` negative flips yet still `PASS` (`23.72 < 24.5`), while `class_bias_shift` (`8.30%` flip rate) was `BLOCK`ed (`29.88`)?**
   Two models trained from different random seeds (`42` vs. `123`) settle into slightly different decision boundaries on ambiguous images, causing symmetric prediction churn (`10.53%` flips, `94` negative flips offset by `103` positive flips, net `+0.45 pp` accuracy gain). However, its predicted class histogram barely shifts (`class_dist_shift = 0.0133`). In contrast, `class_bias_shift` systematically shifts predictions into `cat`/`bird` and away from `dog` (`class_dist_shift = 0.0766`, nearly **6x higher**). Because `RISK_WEIGHTS` assigns `0.30` to `class_dist_shift` (scale `0.15`), the risk score separates systematic bias (`29.88`) from random-seed churn (`23.72`).

3. **Why did `int8_poor_calib` (calibrated with only 10 airplane images) still achieve `85.10%` accuracy and pass (`2.07`)?**
   `CompactCNN` places a `BatchNorm2d` layer after every `Conv2d`, which normalizes channel activations to zero mean and unit variance regardless of input class. Combined with NNCF per-channel weight quantization and bias correction, even 10 single-class images yielded accurate quantization scales (`0.975%` flip rate, `85.10%` val accuracy). We verified that even with `disable_bias_correction=True`, accuracy remained `85.15%`.

4. **Why didn't `temp_shift_silent` ($T=2.5$) trigger `WARN` or `BLOCK`?**
   Dividing all logits by $T = 2.5$ (`logit_scale = 0.4`) preserves the `argmax` ordering, so `flip_rate = 0.0`, `high_conf_flip_rate = 0.0`, and `class_dist_shift = 0.0`. However, `conf_shift` jumps to `0.2065` (`old_mean_conf = 0.8813 -> new_mean_conf = 0.6748`), `jsd = 0.0882`, and `sym_kl = 0.3549`, yielding `risk_score = 16.65` (`PASS` under accuracy-regression thresholds `24.5`/`28.0`). This shows the tool detects calibration drift (`conf_shift` and `jsd` spike while `int8_good_calib` has `conf_shift = 0.0122`), and safety-critical calibration gates can inspect `conf_shift` directly or lower `WARN`.

5. **Why does `disagreement_balanced` use importance weights (`sample_with_importance_weights`) when estimating risk, instead of just averaging the top-$N$ highest-JSD images?**
   If you take an unweighted average over only the top-200 highest-disagreement images, the subset flip rate approaches ~100%, creating severe upward bias against the full-pool risk score (which we observed initially before adding importance weights). In `src/selector.py`, `sample_with_importance_weights` uses a defensive mixture `q_c = 0.80 * normalized_score + 0.20 * uniform` stratified across OLD predicted classes and passes `w_c = (N_c / N) / (k_c * q_c)` to `compute_behavioural_metrics`. This keeps the estimator unbiased while cutting `N = 200` MAE from `2.82` (random) down to `1.63`.

6. **How does `disagreement_balanced` differ from `gini` (DeepGini) and `entropy`?**
   `lowest_confidence`, `gini`, and `entropy` are **single-model** selectors: they only inspect `old_probs` to find inputs where the OLD model was uncertain. Our `disagreement_balanced` uses **both** `old_probs` and `new_probs` (`jsd + 0.5 * flip * conf_old`) and stratifies across all 10 OLD predicted classes. At `N = 200`, it captures **`46.81%`** of all prediction flips compared to `26.35%` (`gini`), `24.61%` (`entropy`), and `14.70%` (`random`).

7. **Why did `prune_moderate` and `prune_heavy` stay `1.1035 MB` and `~0.223 ms/img` in `latency_size.csv`?**
   `make_pruned_model` in `exp2_generate_candidates.py` uses `torch.nn.utils.prune.l1_unstructured` followed by `prune.remove`, which zeros individual weights in dense tensors without changing layer shapes. Standard ONNX Runtime CPU kernels still execute dense convolutions on those zeros, unlike OpenVINO INT8 which genuinely compresses weights to 8-bit (`0.3248 MB`) and runs 2.33x faster (`0.0949 ms/img`).

8. **How fast does the release gate run in CI/CD, and how does it fail a pipeline?**
   Running `src/cli.py` on `1,000` unlabelled images takes **`3.78–6.34 s`** on the laptop CPU (`4.12–4.13 s` for `prune_heavy.onnx`, `3.78–6.34 s` for `int8_good_calib.xml`). When `risk_score >= block_threshold` (`28.0`), `src/cli.py` prints `BLOCKED` and returns **exit code `2`**, causing CI/CD pipelines to fail automatically.

9. **How do you run `ModelRunner` across PyTorch, ONNX, and OpenVINO with the same code?**
   `ModelRunner` in `src/inference.py` dispatches on file extension: `.pt` loads `CompactCNN` in PyTorch CPU, `.onnx` opens an `onnxruntime.InferenceSession` with `CPUExecutionProvider` and `ORT_ENABLE_ALL`, and `.xml` compiles OpenVINO IR onto `"CPU"`. All three return `(N, 10)` float32 logits through `predict_logits` and softmax probabilities through `predict_proba`.

10. **What broke during development and how was it resolved?**
    Three concrete issues were caught and fixed: (a) PyTorch 2.16 defaulted `torch.onnx.export` to `dynamo=True` (requiring `onnxscript`), fixed by passing `dynamo=False` in `src/models.py`; (b) `pyarrow 26` required NumPy 2.0 while `streamlit` + `onnxruntime` on Windows suffered a DLL init access violation if `pyarrow` loaded first, fixed by pinning `pyarrow>=14.0.0,<19.0.0` in `requirements.txt` and importing `onnxruntime` and `torch` before `streamlit` in `app/streamlit_app.py`; and (c) GitHub Actions `pytest -v` failed with `ModuleNotFoundError: No module named 'src'`, fixed by adding `pytest.ini` (`pythonpath = .`) and `python -m pytest -v` in `.github/workflows/ci.yml`.

---

## 6. Honest Limitations

1. **Narrow margin between random-seed churn and mild pruning:** `harmless_reseed` scored `23.72` (`-0.45 pp` acc drop) while `prune_moderate` scored `25.45` (`+2.05 pp` acc drop)—only a `1.73`-point gap—because independent retraining naturally exhibits `10.53%` prediction churn (`94` negative flips).
2. **BatchNorm masks poor INT8 calibration:** On `CompactCNN`, 10-image single-class NNCF INT8 quantization did not fail (`85.10%` acc, `0.975%` flip rate), so our evaluation did not observe an INT8 calibration collapse; non-BN architectures or multi-branch quantized networks would provide a stronger INT8 failure stress test.
3. **Unstructured pruning yields no speed/size benefit:** L1 unstructured pruning does not compress dense ONNX weights or accelerate dense CPU execution (`1.1035 MB`, `0.223 ms/img`); structured channel pruning would be needed for real hardware speedup.
4. **Pure calibration drift without flips passes the accuracy gate:** `temp_shift_silent` ($T=2.5$) scores `16.65` (`PASS`) because `flip_rate` and `class_dist_shift` are `0.0`; applications requiring calibrated probabilities must monitor `conf_shift` (`0.2065`) or `jsd` (`0.0882`) with dedicated thresholds.
5. **Single-dataset & small-CNN scope:** All experiments use `CompactCNN` on CIFAR-10 (`32x32` RGB, 10 classes). Generalizing to larger datasets (e.g., ImageNet), class-imbalanced streams, or object detection requires adapting the divergence metrics and class-balancing quotas.
