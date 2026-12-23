# LabelFree-RegTest

**Preventing Silent Failures in Compressed Edge AI Models through Label-Free Behavioural Regression Testing**

---

## 1. Problem Statement

When deploying neural networks to edge devices (laptops, MCUs, embedded NPUs), teams routinely compress or update a trained **OLD** model into a **NEW** model via INT8/INT4 quantization, weight pruning, or fine-tuning. Standard validation checks aggregate accuracy on a small static test set, which misses **silent behavioural regressions**:
- Class-specific degradation hidden behind small aggregate accuracy shifts (e.g., head-bias or imbalanced fine-tuning drift)
- Confidence calibration collapse (e.g., temperature scaling drift) where top-1 accuracy does not change at all
- Regressions on production-like unlabelled data where ground-truth labels are unavailable or expensive to obtain

**LabelFree-RegTest** compares an **OLD** and a **NEW** image classifier strictly on the **same unlabelled images**, quantifies behavioural drift, selects a small informative subset of images for triage or unbiased fast estimation, computes a **0–100 risk score**, and automatically issues a **`PASS`**, **`WARN`**, or **`BLOCK`** release gate decision (exiting non-zero in CI/CD when blocked). A separate, disjoint labelled validation set is used *only* to verify that the label-free risk score tracks true accuracy degradation, with gate thresholds chosen strictly on a **TUNING** variant split and evaluated on a held-out **TEST** variant split.

---

## 2. Architecture

```mermaid
flowchart LR
    U["Unlabelled Probe Pool<br/>(8,000 CIFAR-10 images, labels stripped)"] --> OLD["OLD Model<br/>(PyTorch / ONNX / OpenVINO)"]
    U --> NEW["NEW Model<br/>(26 Variants: Reseeds, Prune 10-70%,<br/>INT8/INT4/INT3, Bias, Temp, Imb FT)"]
    OLD -->|"p_old (N x 10)"| MET["Label-Free Behavioural Metrics<br/>Flip Rate, High-Conf Flip, JSD,<br/>Sym-KL, Conf Shift, Class TVD"]
    NEW -->|"p_new (N x 10)"| MET
    OLD --> SEL["Informative Selector<br/>Proposed: Disagreement-Balanced<br/>(+ Importance Weighting)"]
    NEW --> SEL
    SEL -->|"N = 200 Selected Probes"| MET
    MET --> RISK["0-100 Risk Score<br/>& Release Gate"]
    RISK -->|"Score < 24.15"| PASS["PASS (exit 0)"]
    RISK -->|"24.15 <= Score < 24.59"| WARN["WARN (exit 0)"]
    RISK -->|"Score >= 24.59"| BLOCK["BLOCKED (exit 2)"]
    VAL["Labelled Validation Set<br/>(2,000 images, ground truth ONLY)"] -.->|"Offline TUNING -> Held-out TEST"| CORR["TEST Spearman r = 0.8556<br/>95% CI: 0.7465 to 0.9713"]
    RISK -.-> CORR
```

### Sensible Defaults & Threshold Selection Protocol
- **Model:** `CompactCNN` (3 conv stages with BatchNorm + GlobalAvgPool, **288,746 parameters**, **1.1035 MB** ONNX FP32).
- **Disjoint Image Split (`seed=42`):** `8,000` unlabelled probe images (labels stripped by `UnlabelledDataset` / `include_labels=False`) + `2,000` labelled validation images (`results/splits_summary.json`, overlap `= 0`).
- **Risk Score Weights (`src/config.py`):** `class_dist_shift` (0.30), `flip_rate` (0.20), `high_conf_flip_rate` (0.20, confidence $\ge 0.70$), `jsd` (0.15), `conf_shift` (0.10), `sym_kl` (0.05). Emphasizing systematic class-distribution TVD and high-confidence flips separates true regressions from natural random-seed prediction churn.
- **Leak-Free Gate Thresholds (`WARN >= 24.15`, `BLOCK >= 24.59`):** The 26 candidate variants are split beforehand into **13 `TUNING`** variants and **13 held-out `TEST`** variants. `exp4_risk_validation.py` selects thresholds **only** on `TUNING` (maximizing balanced accuracy for detecting $\ge 2.0\text{ pp}$ true accuracy loss), then freezes those thresholds and evaluates on unseen `TEST` with 2,000 stratified bootstrap resamples.

---

## 3. How the Risk Score Is Estimated from a Selected Subset Without Bias

Picking only the top-$N$ highest-disagreement images and taking an unweighted mean would **severely inflate** the estimated risk score (a subset full of flipped images looks like ~100% flip rate even when the full pool is 5%). In `src/selector.py`, LabelFree-RegTest separates **human triage** (`select_indices`, deterministic top-$N$ for the dashboard gallery) from **unbiased risk estimation** (`sample_with_importance_weights`):

1. Within each OLD predicted class $c$ (size $N_c$), every unlabelled image $i$ receives an acquisition score $s_i = \text{JSD}(p_{\text{old}}, p_{\text{new}}) + 0.5 \cdot \mathbb{1}[\hat{y}_{\text{old}} \neq \hat{y}_{\text{new}}] \cdot \max_k p_{\text{old}}(k|x_i)$.
2. We sample $k_c \approx N / 10$ images per class using a **defensive mixture distribution** ($\alpha = 0.20$):
   $$q_{c,i} = (1 - \alpha)\,\frac{s_i}{\sum_{j \in C_c} s_j} + \alpha\,\frac{1}{N_c}$$
   so every image has positive selection probability.
3. Each selected image receives an **inverse-propensity (Hansen-Hurwitz) importance weight** $w_i = \frac{N_c / N}{k_c \cdot q_{c,i}}$, which is passed to `compute_behavioural_metrics(..., sample_weights=w)`.
4. Because $\mathbb{E}[w_i \cdot m(x_i)] = \frac{1}{N}\sum_{i=1}^N m(x_i)$, high-disagreement images contribute more samples where variance is highest **without** biasing the population estimate upward (cutting `N = 200` risk-estimation MAE by **37.4%** vs. random sampling across all 26 variants).

---

## 4. Repository Structure

```text
├── .github/workflows/ci.yml            # GitHub Actions CI (python -m pytest -v, no CIFAR-10 download)
├── app/streamlit_app.py                # Interactive dashboard for release gating & flipped-image gallery
├── docs/VIVA_NOTES.md                  # Plain-English viva guide, metric glossary, and 10 faculty Q&As
├── data/                               # CIFAR-10 cache & splits.json (gitignored)
├── models/                             # Baseline + 26 candidate models (<1.2 MB each) + manifest.json
├── results/                            # Reproducible experiment CSVs, JSONs, PNGs, and SUMMARY.md
├── src/
│   ├── config.py                       # Fixed seeds, paths, metric scales, weights, frozen thresholds
│   ├── data.py                         # CIFAR-10 loader & deterministic disjoint splits
│   ├── models.py                       # CompactCNN + ONNX export & PyTorch/ORT verification
│   ├── inference.py                    # Unified CPU runner (.pt, .onnx, OpenVINO .xml)
│   ├── metrics.py                      # Label-free behavioural metrics (weighted) + validation helpers
│   ├── selector.py                     # 5 selectors (top-N triage + importance-weighted estimation)
│   ├── risk.py                         # 0-100 composite risk score + PASS/WARN/BLOCK gate
│   ├── cli.py                          # Automated CLI release gate (exits 2 on BLOCK)
│   └── experiments/                    # One script per experiment (exp1..exp5)
├── tests/test_core.py                  # 8 unit + end-to-end synthetic regression tests
├── pytest.ini
├── requirements.txt
├── PROGRESS.md
└── README.md
```

---

## 5. Windows 11 Setup (CPU Only, Python 3.11)

Tested on **Windows 11**, **Intel Core 5 210H (16 GB RAM, CPU only)** using [`uv`](https://docs.astral.sh/uv/). Always quote Windows paths containing spaces.

```powershell
# 1. Create and activate Python 3.11 virtual environment
uv venv --python 3.11 ".venv"
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch + torchvision, then project dependencies
uv pip install --python ".venv\Scripts\python.exe" --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
```

> **Note:** `requirements.txt` pins `numpy>=1.26.0,<2.0.0` and `pyarrow>=14.0.0,<19.0.0` for compatibility across `openvino`, `nncf`, `onnxruntime`, and `streamlit` on Windows. `src/__init__.py` imports `torch` and `onnxruntime` early to avoid Windows C++ DLL initialization conflicts with `scipy`/`matplotlib`.

---

## 6. How to Run Every Script in Order

```powershell
# Experiment 1: Train baseline OLD CNN (12 epochs), export ONNX & OpenVINO IR, verify 100-image match
& ".venv\Scripts\python.exe" -u -m src.experiments.exp1_train_baseline

# Experiment 2: Generate 26 candidate NEW models (13 tuning, 13 held-out test) in results/variants.csv
& ".venv\Scripts\python.exe" -u -m src.experiments.exp2_generate_candidates

# Experiment 3: Run label-free metrics on 8,000 probes + 5-selector ablation (N=50,100,200,500 x 10 seeds)
& ".venv\Scripts\python.exe" -u -m src.experiments.exp3_selection_ablation

# Experiment 4: Tune thresholds on TUNING (13) and validate on held-out TEST (13) + 2,000 bootstrap CIs
& ".venv\Scripts\python.exe" -u -m src.experiments.exp4_risk_validation

# Experiment 5: Measure CPU latency and on-disk model size across all 27 models
& ".venv\Scripts\python.exe" -u -m src.experiments.exp5_latency_size

# Run automated unit & synthetic end-to-end tests (no CIFAR-10 download required)
& ".venv\Scripts\python.exe" -m pytest -v

# Run CLI release gate on a safe vs. silent-failure model
& ".venv\Scripts\python.exe" -m src.cli --old "models/baseline_old.onnx" --new "models/int8_good_calib.xml" --images 1000 --select 200
& ".venv\Scripts\python.exe" -m src.cli --old "models/baseline_old.onnx" --new "models/class_bias_medium.onnx" --images 1000 --select 200

# Launch interactive Streamlit dashboard
& ".venv\Scripts\python.exe" -m streamlit run "app/streamlit_app.py"
```

---

## 7. Measured Experimental Results

### Baseline Verification (`results/onnx_verification.json`)
- **Architecture:** `CompactCNN` (`288,746` params, `1.118 MB` `.pt`, `1.1035 MB` `.onnx`), trained for 12 epochs (`1,138.21 s` epoch sum) to **`85.05%`** validation accuracy.
- **ONNX vs. PyTorch (100 unlabelled images):** `max_abs_diff = 5.72e-06`, `mean_abs_diff = 1.09e-06`, `argmax_agreement = 100.0%` (`passed = true`).

![Baseline Training Curve](results/training_curve.png)

### Held-Out `TEST` Validation & 95% Bootstrap CIs (`results/validation_summary.json`)
Thresholds selected **strictly on `TUNING`** (`WARN >= 24.15`, `BLOCK >= 24.59`) and evaluated on the unseen **`TEST`** group (2,000 stratified bootstrap resamples; true regression defined as $\Delta\text{Acc} \ge 2.0\text{ pp}$):

| Split Group | Variants ($n$) | Spearman $r$ vs. $\Delta$Acc [95% CI] | Spearman $r$ vs. Neg Flip Rate | Detection Rate [95% CI] | False-Alarm Rate [95% CI] |
|---|---:|---:|---:|---:|---:|
| **Held-out `TEST`** | **13** (6 reg, 7 non) | **0.8556** `[0.7465, 0.9713]` ($p=0.00019$) | **0.9271** | **100.0%** `[100%, 100%]` | **14.29%** `[0%, 42.86%]` |
| `TUNING` (threshold source) | 13 (6 reg, 7 non) | 0.8066 `[0.7167, 0.9681]` ($p=0.00086$) | 0.8528 | 100.0% `[100%, 100%]` | 14.29% `[0%, 42.86%]` |
| All 26 variants | 26 (12 reg, 14 non) | 0.8335 `[0.7542, 0.9263]` | 0.8857 | 100.0% `[100%, 100%]` | 14.29% `[0%, 35.71%]` |

### All 26 Candidate Models (`results/variants.csv`, `results/validation.csv`)

| Variant | Split | Category | Val Acc | True $\Delta$Acc (pp) | Neg Flips (/2000) | Flip Rate | Class TVD | Risk Score | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `prune_70` | `test` | pruning (70% L1) | 16.95% | +68.10 | 1,427 | 84.58% | 0.7570 | **100.00** | `BLOCK` |
| `prune_60` | `test` | pruning (60% L1) | 41.95% | +43.10 | 924 | 56.40% | 0.3878 | **100.00** | `BLOCK` |
| `quant_int3_weights` | `test` | quant (INT3 weights) | 64.50% | +20.55 | 461 | 29.90% | 0.1980 | **95.57** | `BLOCK` |
| `finetune_imb_severe` | `tuning` | drift (40/cls tail) | 68.65% | +16.40 | 397 | 28.43% | 0.2360 | **91.86** | `BLOCK` |
| `prune_50` | `tuning` | pruning (50% L1) | 71.90% | +13.15 | 336 | 23.74% | 0.1261 | **87.36** | `BLOCK` |
| `finetune_imb_medium` | `test` | drift (100/cls tail) | 76.20% | +8.85 | 258 | 19.61% | 0.1619 | **76.55** | `BLOCK` |
| `prune_40` | `test` | pruning (40% L1) | 77.00% | +8.05 | 211 | 17.33% | 0.0918 | **60.79** | `BLOCK` |
| `finetune_imb_mild` | `tuning` | drift (300/cls tail) | 79.60% | +5.45 | 168 | 14.59% | 0.1030 | **52.08** | `BLOCK` |
| `class_bias_strong` | `tuning` | silent drift (1.5x bias) | 80.60% | +4.45 | 138 | 12.50% | 0.1180 | **49.21** | `BLOCK` |
| `quant_int4_weights` | `tuning` | quant (INT4 weights) | 81.60% | +3.45 | 120 | 11.81% | 0.0840 | **39.98** | `BLOCK` |
| `temp_shift_4_0` | `tuning` | silent drift ($T=4.0$) | 85.05% | 0.00 | 0 | 0.00% | 0.0000 | **30.00** | `BLOCK` |
| `class_bias_medium` | `test` | silent drift (1.0x bias) | 82.65% | +2.40 | 84 | 8.30% | 0.0766 | **29.88** | `BLOCK` |
| `prune_30` | `tuning` | pruning (30% L1) | 83.00% | +2.05 | 93 | 9.11% | 0.0443 | **25.45** | `BLOCK` |
| `harmless_reseed_303` | `test` | harmless (`seed=303`) | 84.85% | +0.20 | 106 | 11.06% | 0.0139 | **24.95** | `BLOCK` |
| `harmless_reseed_404` | `test` | harmless (`seed=404`) | 85.50% | -0.45 | 88 | 10.81% | 0.0094 | **23.78** | `PASS` |
| `harmless_reseed_123` | `tuning` | harmless (`seed=123`) | 85.50% | -0.45 | 94 | 10.53% | 0.0133 | **23.72** | `PASS` |
| `harmless_reseed_202` | `tuning` | harmless (`seed=202`) | 85.45% | -0.40 | 80 | 10.29% | 0.0074 | **22.28** | `PASS` |
| `temp_shift_2_5` | `test` | silent drift ($T=2.5$) | 85.05% | 0.00 | 0 | 0.00% | 0.0000 | **16.65** | `PASS` |
| `prune_20` | `test` | pruning (20% L1) | 84.35% | +0.70 | 46 | 5.76% | 0.0248 | **13.77** | `PASS` |
| `class_bias_mild` | `tuning` | silent drift (0.5x bias) | 84.50% | +0.55 | 36 | 4.09% | 0.0370 | **12.83** | `PASS` |
| `harmless_ft_clean` | `test` | harmless (clean FT) | 84.65% | +0.40 | 38 | 4.61% | 0.0278 | **11.95** | `PASS` |
| `prune_10` | `tuning` | pruning (10% L1) | 85.05% | 0.00 | 18 | 2.43% | 0.0141 | **5.93** | `PASS` |
| `temp_shift_1_5` | `tuning` | silent drift ($T=1.5$) | 85.05% | 0.00 | 0 | 0.00% | 0.0000 | **4.08** | `PASS` |
| `int8_good_calib` | `tuning` | NNCF INT8 (500 imgs) | 85.15% | -0.10 | 10 | 1.41% | 0.0046 | **2.70** | `PASS` |
| `int8_medium_calib` | `test` | NNCF INT8 (50 imgs) | 85.20% | -0.15 | 11 | 1.13% | 0.0044 | **2.29** | `PASS` |
| `int8_poor_calib` | `test` | NNCF INT8 (10 imgs) | 85.10% | -0.05 | 10 | 0.97% | 0.0040 | **2.07** | `PASS` |

![Risk Score Validation](results/validation.png)

### Informative Image Selection Ablation (`results/selection_results.csv`, 26 variants x 10 seeds)

| Strategy | $N=50$ MAE | $N=100$ MAE | $N=200$ MAE | $N=500$ MAE | $N=200$ Spearman | $N=200$ Flip Recall |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 7.30 ± 2.09 | 4.82 ± 1.59 | 3.55 ± 1.04 | 1.97 ± 0.64 | 0.980 ± 0.008 | 13.78% |
| `lowest_confidence` | 5.44 ± 1.51 | 4.81 ± 1.39 | 3.28 ± 1.19 | 1.93 ± 0.66 | 0.988 ± 0.006 | 26.73% |
| `gini` (DeepGini) | 6.42 ± 2.24 | 4.88 ± 1.31 | 3.77 ± 1.20 | 1.92 ± 0.75 | 0.979 ± 0.008 | 24.72% |
| `entropy` | 5.76 ± 0.89 | 3.77 ± 0.85 | 3.12 ± 1.07 | 2.11 ± 0.64 | **0.989 ± 0.003** | 23.36% |
| **`disagreement_balanced` (Proposed)** | **4.61 ± 0.87** | **3.75 ± 0.85** | **2.22 ± 0.29** | **1.30 ± 0.34** | 0.987 ± 0.005 | **38.97%** |

At **$N=200$** images (2.5% of the unlabelled pool), `disagreement_balanced` cuts risk-estimation MAE by **37.4%** vs. random sampling (`2.22 ± 0.29` vs. `3.55 ± 1.04`) with **3.5x tighter variance**, while surfacing **2.83x more flips** (`38.97%` vs. `13.78%`) for triage.

![Selection Ablation](results/selection.png)

### CPU Latency and Model Size (`results/latency_size.csv`, 1,000 images, batch 64)
- **ONNX FP32 baseline (`baseline_old`):** `1.1035 MB`, `0.1914 ms/img` (`5,224.2 img/s`).
- **OpenVINO INT8 (`int8_good_calib` / `int8_medium_calib` / `int8_poor_calib`):** `0.3248–0.3249 MB` (**3.40x smaller**), `0.0787–0.1179 ms/img` (**1.62x–2.43x faster**, up to `12,710.2 img/s`).
- **Unstructured pruning (`prune_10..70`) & ONNX FP32 variants:** `1.1035 MB`, `0.1885–0.1935 ms/img`.

![CPU Latency and Model Size](results/latency_size.png)

---

## 8. Honest Limitations

1. **False alarms from independent-reseed churn:** Across 4 independent random-seed retrains, prediction churn sits at `10.29%–11.06%` (`risk_score = 22.28–24.95`). Because `prune_30` (`+2.05 pp`) sits at `25.45`, freezing `BLOCK >= 24.59` from `TUNING` flagged `harmless_reseed_303` (`24.95`, `+0.20 pp` drop), giving a `14.29%` (`1/7`) false-alarm rate on held-out `TEST`. Reducing baseline churn via Positive-Congruent training is a natural next step.
2. **INT8 robustness on BatchNorm-normalized CNNs:** NNCF INT8 quantization with 500, 50, and 10 calibration images all stayed around `85.10–85.20%` (`0.97–1.41%` flip rate) because BatchNorm layers keep activation ranges well-scaled. Harder **INT4** (`81.60%`, risk `39.98`) and **INT3** (`64.50%`, risk `95.57`) weight quantization clearly exposed quantization-induced accuracy degradation.
3. **Pure calibration drift (`temp_shift`) vs. accuracy-drop gate:** Mild/moderate temperature scaling (`T=1.5`, `T=2.5`) preserves `argmax` (`0.0%` flips) and scores `4.08` and `16.65` (`PASS` under the accuracy-drop gate), while severe `T=4.0` crosses `30.00` (`BLOCK`)—counted as a false positive for accuracy drop even though it legitimately catches severe confidence collapse (`conf_shift = 0.3773`).
4. **Unstructured pruning hardware gap:** L1 unstructured pruning zeros weights inside dense tensors without shrinking ONNX file size (`1.1035 MB`) or improving dense CPU latency (`~0.191 ms/img`).
5. **Single-dataset scope:** Experiments evaluate a compact 10-class CNN on CIFAR-10 (`32x32` RGB); larger multi-label or detection models require task-specific divergence metrics.

---

## 9. References

1. Yan, S., Xiong, Y., Kundu, K., Yang, S., Deng, S., Wang, M., Xia, W., & Soatto, S. *Positive-Congruent Training: Towards Regression-Free Model Updates*, CVPR 2021. https://arxiv.org/abs/2011.09161
2. Xie, X., Ma, L., Wang, H., Li, Y., Liu, Y., & Li, X. *DiffChaser: Detecting Disagreements for Deep Neural Networks*, IJCAI 2019. https://ijcai.org/proceedings/2019/800
3. Hooker, S., Courville, A., Clark, G., Dauphin, Y., & Frome, A. *What Do Compressed Deep Neural Networks Forget?*, 2019. https://arxiv.org/abs/1911.05248
4. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018. https://arxiv.org/abs/1712.05877
5. Feng, Y., Shi, Q., Gao, X., Wan, J., Fang, C., & Chen, Z. *DeepGini: Prioritizing Massive Tests to Enhance the Robustness of Deep Neural Networks*, ISSTA 2020. https://arxiv.org/abs/1903.00661
6. Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images (CIFAR-10)*, 2009. https://www.cs.toronto.edu/~kriz/cifar.html
