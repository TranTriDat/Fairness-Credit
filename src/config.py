"""Central configuration for the whole pipeline.

Every tunable choice lives here so that (a) results are reproducible and
(b) the robustness stage (A10) can re-run the pipeline by changing values
instead of editing code.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_XLS = ROOT / "data" / "raw" / "credit_default.xls"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "artifacts" / "models"
PREDICTIONS = ROOT / "artifacts" / "predictions"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

RAW_CSV = INTERIM / "raw.csv"
CLEAN_CSV = PROCESSED / "clean.csv"
TRAIN_IDX = PROCESSED / "train_idx.csv"
TEST_IDX = PROCESSED / "test_idx.csv"
THRESHOLDS_JSON = TABLES / "thresholds.json"
BEST_PARAMS_JSON = TABLES / "best_params.json"

# ------------------------------------------------------- reproducibility
SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
N_BOOT = 1000          # bootstrap replicates for confidence intervals

# ---------------------------------------------------------------- target
TARGET = "default"

# --------------------------------------------- sensitive attributes
# Age is grouped because fairness metrics are defined over groups.
AGE_BINS = [0, 25, 40, 200]
AGE_LABELS = ["<=25", "26-40", ">40"]
SENSITIVE_ATTRS = ["sex", "age_group"]   # group columns used in audits
PRIMARY_ATTR = "age_group"               # attribute targeted by mitigation (A8)

# ------------------------------------------------------- decision costs
# Missing a defaulter (FN) is assumed 5x as costly as wrongly flagging a
# good customer (FP). A10 checks that conclusions survive 3x and 10x.
COST_FN = 5.0
COST_FP = 1.0

# ------------------------------------------------------ model selection
MODEL_NAMES = ["dummy", "logreg", "hgb", "mlp"]
FEATURE_SETS = ["aware", "unaware"]
SELECTION_METRIC = "average_precision"   # = PR-AUC, suited to 22% positives

# ---------------------------------------------------- multi-seed (A12)
# Train/test split seeds for re-evaluating mitigation (RQ3). 42 is the main
# split, so its rows must reproduce mitigation_results.csv exactly.
MULTISEED_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
MULTISEED_LAMBDA = 10.0

# ------------------------------------------------------------- privacy
DP_EPSILONS = [0.1, 0.5, 1.0, 5.0]
DP_REPS = 100

# ------------------------------------------------------- plot palette
# Categorical slots in fixed order (validated CVD-safe for <=3 series).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def ensure_dirs() -> None:
    for d in [INTERIM, PROCESSED, MODELS, PREDICTIONS, TABLES, FIGURES]:
        d.mkdir(parents=True, exist_ok=True)
