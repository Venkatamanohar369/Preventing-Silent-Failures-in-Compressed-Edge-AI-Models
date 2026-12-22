# LabelFree-RegTest

**Preventing Silent Failures in Compressed Edge AI Models through Label-Free Behavioural Regression Testing**

---

## 1. Problem Statement

When deploying neural networks to edge devices (laptops, MCUs, embedded NPUs), teams routinely compress or update a trained **OLD** model into a **NEW** model via INT8 quantization, weight pruning, or fine-tuning. Standard validation checks aggregate accuracy on a small static test set, which misses **silent behavioural regressions**:
- Class-specific degradation hidden behind unchanged average accuracy or shifted predictions
- Confidence calibration collapse (e.g., temperature scaling or logit-bias drift)
- Regressions on production-like unlabelled data where ground-truth labels are unavailable or expensive to obtain

**LabelFree-RegTest** compares an **OLD** and a **NEW** image classifier strictly on the **same unlabelled images**, quantifies behavioural drift, selects a small informative subset of images for triage or fast estimation, computes a **0–100 risk score**, and automatically issues a **`PASS`**, **`WARN`**, or **`BLOCK`** release gate decision (exiting non-zero in CI/CD when blocked). A separate, disjoint labelled validation set is used *only* to verify that the label-free risk score tracks true accuracy degradation.

---

## 2. Architecture

```mermaid
flowchart LR
    U["Unlabelled Probe Pool<br/>(8,000 CIFAR-10 images, labels stripped)"] --> OLD["OLD Model<br/>(PyTorch / ONNX / OpenVINO)"]
    U --> NEW["NEW Model<br/>(INT8 / Pruned / Fine-tuned / Drifted)"]
    OLD -->|"p_old (N x 10)"| MET["Label-Free Behavioural Metrics<br/>Flip Rate, High-Conf Flip, JSD,<br/>Sym-KL, Conf Shift, Class TVD"]
    NEW -->|"p_new (N x 10)"| MET
    OLD --> SEL["Informative Selector<br/>Proposed: Disagreement-Balanced"]
    NEW --> SEL
    SEL -->|"Top-N / Weighted Subset<br/>(e.g., N = 200)"| MET
    MET --> RISK["0-100 Risk Score<br/>& Release Gate"]
    RISK -->|"Score < 24.5"| PASS["PASS (exit 0)"]
    RISK -->|"24.5 <= Score < 28.0"| WARN["WARN (exit 0)"]
    RISK -->|"Score >= 28.0"| BLOCK["BLOCKED (exit 2)"]
    VAL["Labelled Validation Set<br/>(2,000 images, ground truth ONLY)"] -.->|"Offline validation only"| CORR["Spearman r = 0.8333<br/>Detection = 100%, False Alarm = 0%"]
    RISK -.-> CORR
```

### Sensible Defaults
- **Model:** `CompactCNN` (3 conv stages with BatchNorm + GlobalAvgPool, **288,746 parameters**, **1.1035 MB** ONNX FP32).
- **Disjoint Test Split (`seed=42`):** 8,000 unlabelled probe images (labels stripped by `UnlabelledDataset` / `include_labels=False`) + 2,000 labelled validation images (`results/splits_summary.json`).
- **Risk Score Weights (`src/config.py`):** `class_dist_shift` (0.30), `flip_rate` (0.20), `high_conf_flip_rate` (0.20, confidence $\ge 0.70$), `jsd` (0.15), `conf_shift` (0.10), `sym_kl` (0.05). Emphasizing systematic class-distribution TVD and high-confidence flips separates true regressions from natural random-seed prediction churn.
- **Gate Thresholds:** `PASS < 24.5`, `24.5 <= WARN < 28.0`, `BLOCK >= 28.0`.

---

## 3. Repository Structure

```text
├── .github/workflows/ci.yml            # GitHub Actions CI (pytest, no CIFAR-10 download)
├── app/streamlit_app.py                # Interactive dashboard for release gating & flipped-image gallery
├── data/                               # CIFAR-10 cache & splits.json (gitignored)
├── models/                             # Trained & compressed models (<10 MB each) + manifest.json
├── results/                            # Reproducible experiment CSVs, JSONs, PNGs, and SUMMARY.md
├── src/
│   ├── config.py                       # Fixed seeds, paths, metric scales, weights, thresholds
│   ├── data.py                         # CIFAR-10 loader & deterministic disjoint splits
│   ├── models.py                       # CompactCNN + ONNX export & PyTorch/ORT verification
│   ├── inference.py                    # Unified CPU runner (.pt, .onnx, OpenVINO .xml)
│   ├── metrics.py                      # Label-free behavioural metrics + validation-only helpers
│   ├── selector.py                     # 5 selectors (random, lowest_conf, gini, entropy, disagreement_balanced)
│   ├── risk.py                         # 0-100 composite risk score + PASS/WARN/BLOCK gate
│   ├── cli.py                          # Automated CLI release gate (exits 2 on BLOCK)
│   └── experiments/                    # One script per experiment (exp1..exp5)
├── tests/test_core.py                  # Unit + end-to-end synthetic regression tests
├── requirements.txt
├── PROGRESS.md
└── README.md
```

---

## 4. Windows 11 Setup (CPU Only, Python 3.11)

Tested on **Windows 11**, **Intel Core 5 210H (16 GB RAM, CPU only)** using [`uv`](https://docs.astral.sh/uv/). Always quote Windows paths containing spaces.

```powershell
# 1. Create and activate Python 3.11 virtual environment
uv venv --python 3.11 ".venv"
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch + torchvision, then project dependencies
uv pip install --python ".venv\Scripts\python.exe" --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
```

> **Note:** `requirements.txt` pins `numpy>=1.26.0,<2.0.0` and `pyarrow>=14.0.0,<19.0.0` for compatibility across `openvino`, `nncf`, `onnxruntime`, and `streamlit` on Windows.

---

## 5. How to Run Every Script in Order

```powershell
# Experiment 1: Train baseline OLD CNN (12 epochs), export ONNX & OpenVINO IR, verify 100-image match
& ".venv\Scripts\python.exe" -u -m src.experiments.exp1_train_baseline

# Experiment 2: Generate 8 candidate NEW models and record ground-truth accuracy in results/variants.csv
& ".venv\Scripts\python.exe" -u -m src.experiments.exp2_generate_candidates

# Experiment 3: Run label-free metrics on 8,000 probes + 5-selector ablation (N=50,100,200,500 x 10 seeds)
& ".venv\Scripts\python.exe" -u -m src.experiments.exp3_selection_ablation

# Experiment 4: Validate 0-100 risk score against 2,000 labelled images (Spearman r, detection, false alarm)
& ".venv\Scripts\python.exe" -u -m src.experiments.exp4_risk_validation

# Experiment 5: Measure CPU latency and on-disk model size across all variants
& ".venv\Scripts\python.exe" -u -m src.experiments.exp5_latency_size

# Run automated unit & synthetic end-to-end tests (no CIFAR-10 download required)
& ".venv\Scripts\python.exe" -m pytest -v

# Run CLI release gate on a safe vs. risky model
& ".venv\Scripts\python.exe" -m src.cli --old "models/baseline_old.onnx" --new "models/int8_good_calib.xml" --images 1000 --select 200
& ".venv\Scripts\python.exe" -m src.cli --old "models/baseline_old.onnx" --new "models/prune_heavy.onnx" --images 1000 --select 200

# Launch interactive Streamlit dashboard
& ".venv\Scripts\python.exe" -m streamlit run "app/streamlit_app.py"
```

---

## 6. Measured Experimental Results

### Baseline Verification (`results/onnx_verification.json`)
- **Architecture:** `CompactCNN` (`288,746` params, `1.118 MB` `.pt`, `1.1035 MB` `.onnx`), trained for 12 epochs (`1138.21 s` training time) to **`85.05%`** validation accuracy.
- **ONNX vs. PyTorch (100 unlabelled images):** `max_abs_diff = 5.72e-06`, `mean_abs_diff = 1.09e-06`, `argmax_agreement = 100.0%` (`passed = true`).

![Baseline Training Curve](results/training_curve.png)

### Candidate Models & Risk-Gate Validation (`results/variants.csv`, `results/validation.csv`)

| Variant | Category | Size (MB) | Val Acc | True $\Delta$Acc (pp) | Neg Flips (/2000) | Flip Rate | Class TVD | Risk Score | Gate Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `prune_heavy` | pruning (70% L1) | 1.1035 | 16.95% | +68.10 | 1427 | 84.58% | 0.7570 | **100.0** | `BLOCK` |
| `finetune_imbalanced` | drift (skewed classes) | 1.1035 | 72.95% | +12.10 | 326 | 25.21% | 0.2149 | **89.2** | `BLOCK` |
| `class_bias_shift` | silent drift (head bias) | 1.1035 | 82.65% | +2.40 | 84 | 8.30% | 0.0766 | **29.9** | `BLOCK` |
| `prune_moderate` | pruning (30% L1) | 1.1035 | 83.00% | +2.05 | 93 | 9.11% | 0.0443 | **25.5** | `WARN` |
| `harmless_reseed` | harmless (`seed=123`) | 1.1035 | 85.50% | -0.45 | 94 | 10.53% | 0.0133 | **23.7** | `PASS` |
| `temp_shift_silent` | silent drift ($T=2.5$) | 1.1035 | 85.05% | 0.00 | 0 | 0.00% | 0.0000 | **16.6** | `PASS` |
| `int8_good_calib` | NNCF INT8 (500 imgs) | 0.3248 | 85.15% | -0.10 | 10 | 1.41% | 0.0046 | **2.7** | `PASS` |
| `int8_poor_calib` | NNCF INT8 (10 imgs) | 0.3249 | 85.10% | -0.05 | 10 | 0.97% | 0.0040 | **2.1** | `PASS` |

- **Spearman correlation (`risk_score` vs. true $\Delta$Acc):** **`r = 0.8333`** (`p = 0.0102`; Pearson `r = 0.7987`; Spearman vs. negative flip rate `r = 0.8264`).
- **Gate performance ($\ge 2.0\text{ pp}$ accuracy drop as true regression):** **Detection rate = `100.0%`** (`4/4` caught as `WARN`/`BLOCK`; `75.0%` strict `BLOCK`), **False-alarm rate = `0.0%`** (`0/4` non-regressions flagged; `harmless_reseed` passed at `23.72`).

![Risk Score Validation](results/validation.png)

### Informative Image Selection Ablation (`results/selection_results.csv`, 10 seeds)

| Strategy | $N=50$ MAE | $N=100$ MAE | $N=200$ MAE | $N=500$ MAE | $N=200$ Spearman | $N=200$ Flip Recall |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 5.43 ± 2.55 | 3.95 ± 1.34 | 2.82 ± 1.01 | 1.50 ± 0.78 | 0.967 ± 0.037 | 14.70% |
| `lowest_confidence` | 3.85 ± 0.84 | 2.85 ± 0.95 | 2.19 ± 1.05 | 1.17 ± 0.47 | 0.979 ± 0.022 | 29.25% |
| `gini` (DeepGini) | 4.99 ± 1.94 | 4.21 ± 1.41 | 2.77 ± 1.24 | 1.44 ± 0.55 | 0.957 ± 0.030 | 26.35% |
| `entropy` | 4.47 ± 1.42 | 2.46 ± 0.72 | 1.92 ± 0.42 | 1.72 ± 0.69 | **0.986 ± 0.016** | 24.61% |
| **`disagreement_balanced` (Proposed)** | **3.22 ± 1.62** | 2.66 ± 1.45 | **1.63 ± 0.45** | **0.92 ± 0.35** | 0.983 ± 0.015 | **46.81%** |

At **$N=200$** images (2.5% of the unlabelled pool), `disagreement_balanced` cuts risk-estimation MAE by **42.2%** compared to random sampling (`1.63` vs. `2.82`) and captures **3.18x more prediction flips** (`46.81%` vs. `14.70%`) for developer inspection.

![Selection Ablation](results/selection.png)

### CPU Latency and Model Size (`results/latency_size.csv`, 1,000 images, batch 64)

| Model | Format | Size (MB) | Latency (ms/img) | Throughput (img/s) |
|---|---|---:|---:|---:|
| `baseline_old` | ONNX FP32 | 1.1035 | 0.2209 | 4,527.3 |
| `harmless_reseed` | ONNX FP32 | 1.1035 | 0.2156 | 4,637.3 |
| `int8_good_calib` | OpenVINO INT8 | **0.3248** | **0.0949** | **10,534.3** |
| `int8_poor_calib` | OpenVINO INT8 | **0.3249** | **0.0847** | **11,802.6** |
| `prune_moderate` | ONNX FP32 | 1.1035 | 0.2226 | 4,491.8 |
| `prune_heavy` | ONNX FP32 | 1.1035 | 0.2230 | 4,484.5 |
| `finetune_imbalanced` | ONNX FP32 | 1.1035 | 0.2200 | 4,545.1 |
| `temp_shift_silent` | ONNX FP32 | 1.1035 | 0.2383 | 4,197.2 |
| `class_bias_shift` | ONNX FP32 | 1.1035 | 0.2214 | 4,516.4 |

![CPU Latency and Model Size](results/latency_size.png)

---

## 7. Honest Limitations

1. **Tight margin between random-seed churn and mild pruning:** Independent retraining (`harmless_reseed`, `-0.45 pp` accuracy drop) naturally exhibits `10.53%` prediction churn (94 negative flips on 2,000 val images), giving a risk score of `23.72` just below `prune_moderate` (`25.45`, `+2.05 pp`). Future work can reduce baseline churn using Positive-Congruent distillation.
2. **INT8 robustness on BatchNorm-normalized CNNs:** Both 500-image and 10-image NNCF INT8 quantization achieved `~85.1%` accuracy (`0.97–1.41%` flip rate) because BatchNorm layers after every convolution keep activation distributions well-scaled; architectures without BatchNorm or with residual skip-scale mismatches are typically more sensitive to poor calibration.
3. **Unstructured pruning hardware gap:** L1 unstructured pruning zeros weights in place without altering tensor shapes, so dense ONNX Runtime execution shows no size reduction (`1.1035 MB`) or latency speedup unless sparse kernels or structured channel pruning are used.
4. **Confidence calibration drift without label flips:** `temp_shift_silent` ($T=2.5$) leaves `argmax` predictions unchanged (`0.0%` flip rate) while degrading probability calibration (`conf_shift = 0.2065`, `jsd = 0.0882`), scoring `16.65` (`PASS` under accuracy-regression thresholds); calibration-sensitive applications may lower the `WARN` threshold or inspect `conf_shift` directly.
5. **Single-dataset scope:** Experiments evaluate a compact 10-class CNN on CIFAR-10 (`32x32` RGB); larger multi-label or detection models would require task-specific divergence metrics.

---

## 8. References

1. Yan, S., Xiong, Y., Kundu, K., Yang, S., Deng, S., Wang, M., Xia, W., & Soatto, S. *Positive-Congruent Training: Towards Regression-Free Model Updates*, CVPR 2021. https://arxiv.org/abs/2011.09161
2. Xie, X., Ma, L., Wang, H., Li, Y., Liu, Y., & Li, X. *DiffChaser: Detecting Disagreements for Deep Neural Networks*, IJCAI 2019. https://ijcai.org/proceedings/2019/800
3. Hooker, S., Courville, A., Clark, G., Dauphin, Y., & Frome, A. *What Do Compressed Deep Neural Networks Forget?*, 2019. https://arxiv.org/abs/1911.05248
4. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018. https://arxiv.org/abs/1712.05877
5. Feng, Y., Shi, Q., Gao, X., Wan, J., Fang, C., & Chen, Z. *DeepGini: Prioritizing Massive Tests to Enhance the Robustness of Deep Neural Networks*, ISSTA 2020. https://arxiv.org/abs/1903.00661
6. Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images (CIFAR-10)*, 2009. https://www.cs.toronto.edu/~kriz/cifar.html
