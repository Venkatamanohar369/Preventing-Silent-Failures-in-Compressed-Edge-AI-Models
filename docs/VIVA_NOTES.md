# LabelFree-RegTest — Viva & Faculty Review Notes

---

## 1. Plain-English Explanation of the Project

When an edge AI team updates or compresses an image classifier—for example, quantizing a PyTorch/ONNX model to INT8/INT4/INT3, pruning weights, or fine-tuning on new data—the **NEW** model can look fine on aggregate checks while silently failing on specific classes, over-confident wrong predictions, or shifted confidence scores. In real deployments, teams also rarely have fresh ground-truth labels for production-like field images.

**LabelFree-RegTest** acts as an automated **safety gate before release**. It takes the **OLD** reference model and the **NEW** candidate model, runs both on the exact same **unlabelled** probe images (`8,000` CIFAR-10 test images with labels stripped), and measures how their output probability distributions diverge (prediction flips, high-confidence flips, Jensen-Shannon divergence, symmetric KL divergence, confidence shift, and predicted class-distribution shift). Because inspecting thousands of images is impractical, our proposed **`disagreement_balanced`** selector picks a small, class-balanced subset (for example `N = 200` images) using **defensive stratified importance sampling** so the estimated risk score remains **mathematically unbiased** while cutting estimation error by `37.4%` vs. random sampling. Finally, the tool combines the behavioural metrics into a **0–100 risk score** and outputs **`PASS`**, **`WARN`**, or **`BLOCK`** (returning exit code `2` in CI/CD).

To validate without data leakage, we evaluated **26 NEW candidate variants** split evenly into **13 `TUNING`** variants (used *only* to choose `WARN >= 24.15` and `BLOCK >= 24.59`) and **13 held-out `TEST`** variants (never used for tuning), tested against a separate `2,000`-image labelled validation set with **2,000 stratified bootstrap resamples**.

---

## 2. What Each File Does (One Line Each)

- [`src/__init__.py`](../src/__init__.py): Imports `torch` and `onnxruntime` early to prevent Windows C++ DLL initialization conflicts before `scipy`/`matplotlib`.
- [`src/config.py`](../src/config.py): Centralizes paths, fixed seeds (`42`, `123`), split sizes (`8000`/`2000`), metric scales, `RISK_WEIGHTS`, and frozen TUNING thresholds (`24.15`, `24.59`).
- [`src/data.py`](../src/data.py): Downloads CIFAR-10, builds deterministic disjoint splits (`data/splits.json`), and strips labels via `UnlabelledDataset` and `include_labels=False`.
- [`src/models.py`](../src/models.py): Defines `CompactCNN` (`288,746` params, with `logit_scale`/`logit_bias` buffers), saves/loads `.pt`, exports ONNX (`dynamo=False`), and verifies PyTorch-vs-ORT parity.
- [`src/inference.py`](../src/inference.py): Provides `ModelRunner` to run CPU inference and timing uniformly across `.pt`, `.onnx` (ONNX Runtime), and `.xml` (OpenVINO IR).
- [`src/metrics.py`](../src/metrics.py): Computes label-free behavioural metrics (supporting inverse-propensity `sample_weights`) plus separate validation-only accuracy/flip helpers.
- [`src/selector.py`](../src/selector.py): Implements 5 unlabelled selectors (`random`, `lowest_confidence`, `gini`, `entropy`, and proposed `disagreement_balanced`) for both top-$N$ triage (`select_indices`) and unbiased risk estimation (`sample_with_importance_weights`).
- [`src/risk.py`](../src/risk.py): Combines normalized behavioural metrics into the `0–100` `risk_score` and maps it to `PASS`, `WARN`, or `BLOCK`.
- [`src/cli.py`](../src/cli.py): Command-line CI/CD release gate comparing `--old` and `--new` models, printing the decision, saving JSON reports, and exiting `2` when blocked.
- [`src/experiments/exp1_train_baseline.py`](../src/experiments/exp1_train_baseline.py): Trains `CompactCNN` (`seed=42`, 12 epochs, optional `OneCycleLR`), exports ONNX + OpenVINO FP32 IR, and verifies 100-image PyTorch-vs-ONNX parity.
- [`src/experiments/exp2_generate_candidates.py`](../src/experiments/exp2_generate_candidates.py): Generates **26 NEW variants** (4 reseeds + 1 clean FT, 10–70% pruning, 3 class-bias shifts, 3 temp shifts, 3 imbalanced FTs, 3 NNCF INT8, INT4/INT3 weight quant) split into `tuning` (13) and `test` (13).
- [`src/experiments/exp3_selection_ablation.py`](../src/experiments/exp3_selection_ablation.py): Computes full 8,000-image label-free metrics and runs the 5-selector ablation across all 26 variants (`N = 50, 100, 200, 500` x 10 seeds).
- [`src/experiments/exp4_risk_validation.py`](../src/experiments/exp4_risk_validation.py): Tunes thresholds strictly on `TUNING` (13 variants), freezes them, and evaluates held-out `TEST` (13 variants) and `ALL` (26) with 2,000 stratified bootstrap CIs.
- [`src/experiments/exp5_latency_size.py`](../src/experiments/exp5_latency_size.py): Benchmarks on-disk size (KB/MB) and CPU inference latency (`ms/img`, `img/s`) across all 27 models on 1,000 images.
- [`app/streamlit_app.py`](../app/streamlit_app.py): Interactive Streamlit dashboard showing the `PASS`/`WARN`/`BLOCKED` badge, metrics, flipped-image gallery, informative-image selector slider, and validation charts.
- [`tests/test_core.py`](../tests/test_core.py): Runs 8 fast unit and synthetic end-to-end CLI tests without needing CIFAR-10 downloads.
- [`pytest.ini`](../pytest.ini) & [`.github/workflows/ci.yml`](../.github/workflows/ci.yml): Configures `pythonpath = .` and runs `python -m pytest -v` automatically on GitHub Actions on every push/PR.

---

## 3. What Each Metric Means in Simple Words

- **`flip_rate`**: Fraction of unlabelled images where NEW predicts a different class than OLD.
- **`high_conf_flip_rate`**: Fraction of flips among images where OLD was at least `70%` confident.
- **`jsd` (Jensen-Shannon Divergence)**: Bounded (`0`–`1`) symmetric distance between OLD and NEW probability distributions per image.
- **`sym_kl` (Symmetric KL Divergence)**: `0.5 * (KL(p_old || p_new) + KL(p_new || p_old))`, sensitive to sharp probability shifts.
- **`conf_shift` & `signed_conf_shift`**: Average `|max(p_new) - max(p_old)|` and signed `max(p_new) - max(p_old)`—detects silent over/under-confidence even when `flip_rate = 0`.
- **`class_dist_shift` (Class TVD)**: Total Variation Distance (`0.5 * sum(|h_old - h_new|)`) between predicted class histograms—separates random cancelling churn from systematic class bias.
- **`cosine_dist`**: Mean `1 - cos(p_old, p_new)` across probability vectors.
- **`mae_mean` / `spearman_mean` / `flip_recall_mean`**: How accurately a small importance-weighted subset reproduces the full-pool risk score (MAE), ranks the 26 models (Spearman), and surfaces flipped predictions for human inspection (`flip_recall`).
- **`acc_drop` & `negative_flips`**: Validation-only ground-truth metrics (`old_acc - new_acc`, and cases where OLD was right but NEW became wrong).

---

## 4. Key Measured Results (Exact Numbers from `results/`)

- **Baseline (`results/onnx_verification.json`):** `CompactCNN` (`288,746` params, `1.1035 MB` ONNX) reached **`85.05%`** val accuracy (`1,138.21 s`); 100-image PyTorch vs. ONNX `max_abs_diff = 5.722e-06`, `argmax_agreement = 1.0`.
- **Held-out `TEST` Group (`n = 13`: 6 regressions ≥ 2 pp, 7 non-regressions, thresholds `WARN >= 24.15, BLOCK >= 24.59` from `TUNING` only):**
  - **Spearman $r$ vs. true $\Delta$Acc:** **`0.8556`** (`95% CI [0.7465, 0.9713]`, `p = 0.000192`)
  - **Spearman $r$ vs. negative flip rate:** **`0.9271`** (`Pearson r = 0.8138`)
  - **Detection rate:** **`100.0%`** (`6/6`, `95% CI [1.0000, 1.0000]`)
  - **False-alarm rate:** **`14.29%`** (`1/7`, `95% CI [0.0000, 0.4286]`; `harmless_reseed_303` scored `24.95` with `+0.20 pp` drop)
- **All 26 Variants:** `Spearman r = 0.8335` (`95% CI [0.7542, 0.9263]`), `Detection = 100.0%` (`12/12`), `False-alarm = 14.29%` (`2/14`, `95% CI [0.0000, 0.3571]`: `harmless_reseed_303` at `24.95` and `temp_shift_4_0` at `30.00`).
- **Silent Failure Highlights:**
  - `class_bias_medium` (`test`): `+2.40 pp` true drop, `8.30%` flips, `class_dist_shift = 0.0766` -> **`29.88` (`BLOCK`)**.
  - `finetune_imb_medium` (`test`): `+8.85 pp` true drop, `class_dist_shift = 0.1619` -> **`76.55` (`BLOCK`)**.
  - `quant_int4_weights` (`tuning`): `+3.45 pp` true drop -> **`39.98` (`BLOCK`)**; `quant_int3_weights` (`test`): `+20.55 pp` -> **`95.57` (`BLOCK`)**.
  - `temp_shift_1_5 / 2_5 / 4_0`: `0.00 pp` acc drop and `0.0%` flips, yet `conf_shift` scales monotonically (`0.0680 -> 0.2065 -> 0.3773`) and risk rises (`4.08 -> 16.65 -> 30.00`).
- **Selection at `N = 200` (26 variants x 10 seeds):** `disagreement_balanced` got `MAE = 2.2206 ± 0.2944` vs. `random` `3.5455 ± 1.0429` (**37.4% lower MAE**), `Spearman = 0.9873 ± 0.0052`, `Flip Recall = 38.97%` vs. `13.78%`.
- **Compression (`results/latency_size.csv`):** OpenVINO INT8 (`0.3248–0.3249 MB`, `0.0787–0.1179 ms/img`) is **3.40x smaller** and **1.62x–2.43x faster** than ONNX FP32 (`1.1035 MB`, `0.1914 ms/img`).

---

## 5. Top 10 Viva Questions & Answers (Grounded in Code & Results)

1. **You only had 8 variants originally—how do you know your correlation and thresholds generalize?**
   We expanded to **26 NEW variants** across full sweeps (4 independent reseeds, 1 clean fine-tune, 10–70% pruning, 3 class-bias shifts, 3 temperature shifts, 3 imbalanced fine-tunes, 3 NNCF INT8, and INT4/INT3 weight quantization), split them into **13 `TUNING`** and **13 held-out `TEST`** variants, froze the thresholds (`WARN >= 24.15`, `BLOCK >= 24.59`) strictly from `TUNING`, and measured **`Spearman r = 0.8556` (`95% CI [0.7465, 0.9713]`)**, **`100%` detection (`6/6`)**, and **`14.29%` false-alarm rate (`1/7`)** on unseen `TEST`.

2. **Why did `harmless_reseed_303` trigger a false alarm (`24.95`) while the other 3 reseeds passed (`22.28–23.78`)?**
   Independent training runs from different random seeds exhibit `10.29%–11.06%` prediction churn on ambiguous inputs. `harmless_reseed_303` had `11.06%` flips and `4.45%` high-confidence flips (putting its risk at `24.95`), just `0.36` points above the frozen `TUNING` threshold (`24.59`) set by `prune_30` (`25.45`, `+2.05 pp`). Reporting `14.29%` (`1/7`) false alarms honestly reflects the real physical overlap between random-seed churn and mild pruning.

3. **Why doesn't selecting high-disagreement images bias the estimated risk score upward?**
   Unweighted averaging of top-$N$ disagreements *would* bias the risk upward (~100% flips). In `src/selector.py`, `sample_with_importance_weights` samples within each class stratum from a defensive mixture `q_c = 0.80 * normalized_score + 0.20 * uniform` and applies inverse-propensity weights `w_c = (N_c / N) / (k_c * q_c)` inside `compute_behavioural_metrics(..., sample_weights=w)`. By Hansen-Hurwitz estimation, this is mathematically unbiased while reducing `N = 200` MAE from `3.55` (random) to `2.22`.

4. **Which failures in your results are truly "silent" rather than obvious collapses like `prune_70` (`16.95%`)?**
   The strongest silent-failure cases are `class_bias_medium` (`+2.40 pp` drop, `8.30%` flips, `class_dist_shift = 0.0766`, risk `29.88 -> BLOCK`), `class_bias_strong` (`+4.45 pp`, risk `49.21 -> BLOCK`), `quant_int4_weights` (`+3.45 pp`, risk `39.98 -> BLOCK`), `finetune_imb_mild` (`+5.45 pp`, risk `52.08 -> BLOCK`), and `temp_shift_4_0` (`0.00 pp` acc drop, `conf_shift = 0.3773`, risk `30.00 -> BLOCK`).

5. **How do you guarantee the testing tool never reads ground-truth labels?**
   `UnlabelledDataset` and `load_array_split(..., include_labels=False)` in `src/data.py` discard labels, and `results/splits_summary.json` verifies `unlabelled_overlap_with_val = 0`. Labels are used *only* in `exp2` (logging `variants.csv`) and `exp4` (`compute_labelled_metrics`).

6. **Why did `int8_poor_calib` (10 single-class images) still achieve `85.10%` accuracy, whereas `quant_int4_weights` dropped to `81.60%`?**
   `CompactCNN` has `BatchNorm2d` after every convolution, stabilizing activation ranges even on 10 calibration images (`int8_poor_calib` risk `2.07`), whereas dropping bit-width aggressively to **INT4** (`81.60%`, risk `39.98`) and **INT3** (`64.50%`, risk `95.57`) introduces real weight quantization error that our tool catches without labels.

7. **How does `disagreement_balanced` differ from `gini` (DeepGini) and `entropy`?**
   `lowest_confidence`, `gini`, and `entropy` only read `old_probs` (single-model uncertainty). `disagreement_balanced` uses both `old_probs` and `new_probs` (`jsd + 0.5 * flip * conf_old`) and stratifies evenly across all 10 predicted classes—giving `37.4%` lower risk-estimation MAE than random (`2.22` vs. `3.55`) and `2.83x` higher flip recall (`38.97%` vs. `13.78%`) at `N = 200`.

8. **Why didn't `prune_10..70` shrink the ONNX file size (`1.1035 MB`) or speed up CPU inference (`~0.191 ms/img`)?**
   `torch.nn.utils.prune.l1_unstructured` zeros weights inside dense tensors without changing tensor shapes, so ONNX Runtime still executes dense convolutions—unlike OpenVINO INT8 (`0.3248 MB`, `0.0787–0.1179 ms/img`).

9. **How does the CLI release gate integrate with CI/CD?**
   `src/cli.py` compares `--old` and `--new` on unlabelled probes in `~4 s` on CPU and returns exit code `2` whenever `risk_score >= block_threshold` (`24.59`). `.github/workflows/ci.yml` runs `python -m pytest -v` on every push.

10. **What engineering bugs did you encounter and resolve?**
    Fixed PyTorch 2.16 `dynamo=False` ONNX export (`src/models.py`), Windows `pyarrow`/`onnxruntime` DLL load-order conflicts (`pyarrow<19` + early imports in `src/__init__.py` and `app/streamlit_app.py`), and Linux CI `ModuleNotFoundError: No module named 'src'` (`pytest.ini` + `python -m pytest -v`).

---

## 6. Honest Limitations

1. **False alarms on borderline reseed churn:** Independent retraining (`10.29–11.06%` churn) sits very close to mild pruning (`prune_30` at `25.45`), causing `1/7` (`14.29%`) false alarms (`harmless_reseed_303` at `24.95`) on held-out `TEST`.
2. **NNCF INT8 resilience on BatchNorm CNNs:** All 3 NNCF INT8 variants (500, 50, 10 calib images) stayed within `0.15 pp` of baseline (`85.10–85.20%`); INT4/INT3 weight quantization was needed to observe real quantization regressions.
3. **Mild/moderate temperature scaling vs. accuracy gate:** `temp_shift_1_5` (`4.08`) and `temp_shift_2_5` (`16.65`) pass the accuracy-regression threshold because `flip_rate = 0`; `temp_shift_4_0` (`30.00`) blocks cleanly on calibration collapse (`conf_shift = 0.3773`) but counts as an accuracy-gate false positive (`0.0 pp` drop).
4. **Unstructured pruning yields no hardware speedup:** Zeroing individual weights without structured channel removal leaves size (`1.1035 MB`) and latency (`~0.191 ms/img`) unchanged.
5. **Single-dataset scope:** Validated on CIFAR-10 (`32x32` RGB, 10 classes) with `CompactCNN`.
