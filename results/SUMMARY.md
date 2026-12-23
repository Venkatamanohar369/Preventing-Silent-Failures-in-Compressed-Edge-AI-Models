# LabelFree-RegTest — Viva Quick Summary (6 Key Measured Numbers)

1. **Held-Out `TEST` Rank Correlation: `Spearman r = 0.8556` (`95% CI [0.7465, 0.9713]`, `p = 0.000192`)**
   Evaluated on 13 unseen `TEST` variants (out of 26 total NEW models) without reading a single ground-truth label, the risk score strongly tracks true accuracy loss and correlates at `r = 0.9271` with negative flip rate.

2. **Held-Out `TEST` Detection Rate: `100.0%` (`6/6` regressions caught, `95% CI [100%, 100%]`)**
   Using thresholds frozen strictly on `TUNING` (`WARN >= 24.15`, `BLOCK >= 24.59`), the gate caught every unseen regression ≥2.0 pp including silent `class_bias_medium` (`+2.40 pp`), `prune_40`, `finetune_imb_medium`, `quant_int3_weights`, `prune_60`, and `prune_70` (and `12/12` across all 26 variants).

3. **Held-Out `TEST` False-Alarm Rate: `14.29%` (`1/7` non-regressions flagged, `95% CI [0.0%, 42.86%]`)**
   Across 4 independent random-seed retrains, `harmless_reseed_303` (`11.06%` churn, `risk = 24.95`) narrowly crossed `24.59` while `harmless_reseed_404` (`23.78`), `harmless_reseed_123` (`23.72`), `harmless_reseed_202` (`22.28`), `harmless_ft_clean` (`11.95`), and all 3 INT8 variants (`2.07–2.70`) passed cleanly.

4. **Informative Selection vs. Random (`N = 200` images, 26 variants x 10 seeds): `37.4%` lower Risk MAE (`2.22 ± 0.29` vs. `3.55 ± 1.04`) and `3.5x` lower variance**
   Using inverse-propensity importance weights (`sample_with_importance_weights`) keeps the subset risk estimate unbiased while concentrating probes in high-disagreement regions, and captures `38.97%` of all flips vs. `13.78%` for random sampling (`2.83x`).

5. **CPU Inference & Gate Speed: `0.1179 ms/img` for OpenVINO INT8 vs. `0.1914 ms/img` for ONNX FP32 (`~4 s` CLI gate on `1,000` images)**
   OpenVINO INT8 quantization shrinks the model `3.40x` (`0.3248 MB` vs. `1.1035 MB`) and speeds up CPU inference `1.62x–2.43x` across INT8 variants, while the full CLI gate finishes in ~4 seconds on a laptop CPU.

6. **Number of Unlabelled Inputs Needed: `200` images (`2.5%` of the 8,000-image probe pool)**
   With just `200` selected unlabelled images, `disagreement_balanced` reproduces the full 8,000-image risk ranking at `Spearman = 0.987 ± 0.005` (`0.995 ± 0.003` and `MAE = 1.30 ± 0.34` at `N = 500`).
