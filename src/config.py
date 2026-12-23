"""Central configuration: paths, seeds, CIFAR-10 constants, and default thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_PATH = DATA_DIR / "splits.json"
SPLITS_SUMMARY_PATH = RESULTS_DIR / "splits_summary.json"

SEED = 42
ALT_SEED = 123  # Used for the harmless retrained variant

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# Standard CIFAR-10 channel mean and std
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Disjoint test-set split:
#   - 8,000 images -> UNLABELLED probe pool (tool NEVER reads their labels)
#   - 2,000 images -> LABELLED validation set (used ONLY to validate risk score)
UNLABELLED_POOL_SIZE = 8000
LABELLED_VAL_SIZE = 2000

# Calibration pool sizes (drawn from CIFAR-10 training set)
GOOD_CALIB_SIZE = 500
POOR_CALIB_SIZE = 10

# Selection ablation budgets and repeats
SELECTION_BUDGETS = [50, 100, 200, 500]
SELECTION_SEEDS = list(range(10))

# Confidence threshold for high-confidence flips
HIGH_CONF_THRESHOLD = 0.70

# Risk score normalization scales (each maps raw metric -> [0, 1] before weighting)
RISK_SCALES = {
    "flip_rate": 0.25,            # 25% flips saturates this component
    "high_conf_flip_rate": 0.15,  # 15% high-conf flips saturates this component
    "jsd": 0.20,                  # JSD of 0.20 saturates this component
    "sym_kl": 1.00,               # symmetric KL of 1.0 saturates this component
    "conf_shift": 0.25,           # |Δconfidence| of 0.25 saturates this component
    "class_dist_shift": 0.15,     # TVD of 0.15 saturates this component
}

# Weights summing to 1.0 (emphasizes systematic class drift and high-conf flips
# over symmetric random-reseed churn)
RISK_WEIGHTS = {
    "flip_rate": 0.20,
    "high_conf_flip_rate": 0.20,
    "jsd": 0.15,
    "sym_kl": 0.05,
    "conf_shift": 0.10,
    "class_dist_shift": 0.30,
}

# Release gate thresholds on the 0-100 risk score (selected strictly on TUNING variants)
DEFAULT_WARN_THRESHOLD = 24.15
DEFAULT_BLOCK_THRESHOLD = 24.59
