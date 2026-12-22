# LabelFree-RegTest — Viva Quick Summary (6 Key Measured Numbers)

1. **Rank Correlation with True Accuracy Drop: `Spearman r = 0.8333` (`p = 0.0102`)**
   Our label-free risk score—computed without a single ground-truth label—strongly tracks the true accuracy drop measured on the held-out 2,000-image validation set across all 8 candidate models.

2. **Regression Detection Rate: `100.0%` (`4/4` caught as `WARN`/`BLOCK`, `75.0%` strictly `BLOCK`ed)**
   Every compressed or drifted model that lost at least 2.0 percentage points of accuracy (`prune_heavy`, `finetune_imbalanced`, `class_bias_shift`, `prune_moderate`) was flagged before release.

3. **False-Alarm Rate: `0.0%` (`0/4` benign updates flagged; `harmless_reseed` scored `23.72 -> PASS`)**
   Using thresholds `WARN >= 24.5` and `BLOCK >= 28.0` and weighting systematic class-distribution shift heavily, the gate cleared all benign updates including an independently retrained random-seed model.

4. **Informative Selection vs. Random (`N = 200` images): `42.2%` lower Risk MAE (`1.63` vs. `2.82`) and `3.18x` higher Flip Recall (`46.81%` vs. `14.70%`)**
   Across 10 random seeds, our proposed `disagreement_balanced` selector reproduces the full 8,000-image risk score much more accurately than random sampling while surfacing over three times as many flipped predictions for engineer review.

5. **CLI Gate Runtime: `3.78–4.12 seconds` for `1,000` unlabelled images on CPU**
   Comparing an OLD ONNX model and a NEW compressed OpenVINO/ONNX model runs in about 4 seconds on an Intel Core 5 210H laptop CPU (`0.0949 ms/img` for OpenVINO INT8 vs. `0.2209 ms/img` for ONNX FP32), making it fast enough for every CI/CD commit.

6. **Number of Unlabelled Inputs Needed: `200` images (2.5% of the 8,000-image probe pool)**
   With just `200` selected unlabelled images, `disagreement_balanced` achieves `Spearman = 0.983 ± 0.015` agreement with the full 8,000-image risk ranking and `MAE = 1.63 ± 0.45` points on the 0–100 scale.
