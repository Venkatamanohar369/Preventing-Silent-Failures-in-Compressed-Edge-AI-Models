# LabelFree-RegTest — Progress Log

Each line records a completed stage, what was run, and key measured numbers.

- [2026-12-22] Stage 0: Approved plan received. Starting Stage 1 (environment setup and repository scaffold).
- [2026-12-22] Stage 1: Created Python 3.11.15 `.venv` via `uv`, installed CPU-only torch 2.16.0+cpu, torchvision 0.29.2+cpu, onnx 1.24.0, onnxruntime 1.32.0, openvino 2026.5.1, nncf 3.5.0, numpy 1.26.4, scipy, scikit-learn, pandas, matplotlib, streamlit, pytest; wrote requirements.txt, .gitignore, src/, tests/, app/, .github/workflows/.
- [2026-12-22] Stage 2: Trained `CompactCNN` (288,746 params, 12 epochs, seed=42) in 1156.3s -> val_acc=85.05% (2,000 labelled val images), unlabelled_pool=8,000. Exported ONNX (1.1035 MB) and OpenVINO IR; ONNX vs PyTorch on 100 images: max_abs_diff=5.72e-06, argmax_agreement=100.0%.
- [2026-12-22] Stage 3: Generated 8 candidate NEW models in 1184.1s (`results/variants.csv`). Labelled val_acc: `harmless_reseed` 85.50%, `int8_good_calib` 85.15% (0.325 MB), `int8_poor_calib` 85.10% (0.325 MB; resilient due to BatchNorm + NNCF bias correction), `prune_moderate` 83.00%, `prune_heavy` 16.95%, `finetune_imbalanced` 72.95%, `temp_shift_silent` 85.05%, `class_bias_shift` 82.65%.
- [2026-12-22] Stage 4: Ran label-free behavioural metrics on 8,000 unlabelled probes + 5-selector ablation (N=50,100,200,500 x 10 seeds, `results/selection_results.csv`, `results/selection.png`) in 21.7s. At N=200, `disagreement_balanced` achieved MAE=1.63±0.45 (vs random 2.82±1.01), Spearman=0.983±0.015, and FlipRecall=46.81% (vs random 14.70%).
- [2026-12-22] Stage 5: Validated 0-100 risk score against 2,000 labelled val images (`results/validation.csv`, `results/validation.png`): Spearman r=0.8333 (p=0.0102) vs true ΔAcc, Spearman r=0.8264 vs negative flip rate; thresholds WARN>=24.5, BLOCK>=28.0 yielded 100.0% detection rate (75.0% strict BLOCK) and 0.0% false-alarm rate (`harmless_reseed` risk=23.72 -> PASS).
- [2026-12-22] Stage 6: Verified `src/cli.py`, GitHub Actions CI (`.github/workflows/ci.yml`), and `pytest -v` (8/8 tests passed in 5.56s without CIFAR-10 download).
