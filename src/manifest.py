"""A11 - Results manifest: which output feeds which report section / slide.

Also verifies every expected output exists, so a missing file is caught
before writing the report.
"""
import pandas as pd

from . import config as C
from .utils import save_table

MANIFEST = [
    # file, kind, stage, report section, slide, what it shows
    ("dataset_summary.csv", "table", "A1", "3.1", "4", "rows, columns, default rate, source"),
    ("data_dictionary.csv", "table", "A1", "3.1 / App.", "4", "23 variables: meaning, range"),
    ("cleaning_log.csv", "table", "A2", "3.2", "5", "each cleaning rule and rows affected"),
    ("split_summary.csv", "table", "A2", "3.2", "5", "train/test sizes and balance"),
    ("base_rates.csv", "table", "A3", "3.3", "6", "default rate by group, Wilson CI, chi2"),
    ("fig_base_rates.png", "figure", "A3", "3.3", "6", "base rates differ across groups"),
    ("limit_by_group.csv", "table", "A3", "3.3", "7", "credit limit by group (historical bias)"),
    ("fig_limit_by_group.png", "figure", "A3", "3.3", "7", "young clients get lower limits"),
    ("proxy_auc.csv", "table", "A3", "3.4", "7", "AUC of predicting group from other inputs"),
    ("proxy_importance.csv", "table", "A3", "3.4", "7", "which columns act as proxies"),
    ("fig_proxy_auc.png", "figure", "A3", "3.4", "7", "proxy strength"),
    ("pca_scree.csv", "table", "A3", "3.5", "backup", "PCA explained variance"),
    ("fig_pca.png", "figure", "A3", "3.5", "backup", "PCA scree + projections"),
    ("kmeans_silhouette.csv", "table", "A3", "3.5", "backup", "k-means silhouette by k"),
    ("feature_table.csv", "table", "A4", "4.1", "8", "engineered features and definitions"),
    ("feature_dimensions.csv", "table", "A4", "3.1 / 4.1", "4", "dimensions after encoding"),
    ("cv_results.csv", "table", "A5", "4.2", "backup", "best hyper-parameters, CV PR-AUC"),
    ("performance.csv", "table", "A6", "5.1", "9", "test metrics with bootstrap CIs"),
    ("model_comparison.csv", "table", "A6", "5.1", "9", "paired bootstrap model differences"),
    ("aic_bic.csv", "table", "A6", "5.1", "backup", "AIC/BIC of logistic variants"),
    ("odds_ratios_logreg_aware.csv", "table", "A6", "5.1", "backup", "top logistic odds ratios"),
    ("fig_performance_aware.png", "figure", "A6", "5.1", "9", "ROC, PR, calibration"),
    ("fig_performance_unaware.png", "figure", "A6", "App.", "backup", "same, unaware"),
    ("fairness_audit.csv", "table", "A7", "5.2", "10", "fairness gaps with CIs, all models"),
    ("fairness_group_rates.csv", "table", "A7", "5.2", "backup", "TPR/FPR/PPV per group"),
    ("fig_fairness_gaps.png", "figure", "A7", "5.2", "10", "aware vs unaware gaps"),
    ("fairness_intersectional.csv", "table", "A7", "5.2", "backup", "sex x age groups"),
    ("kleinberg_policies.csv", "table", "A7", "5.3", "11", "equalising one criterion"),
    ("fig_kleinberg.png", "figure", "A7", "5.3", "11", "impossibility, empirically"),
    ("counterfactual_flip.csv", "table", "A7", "5.2", "backup", "flip SEX / shift AGE"),
    ("mitigation_results.csv", "table", "A8", "5.4", "12", "all mitigation configurations"),
    ("fig_pareto.png", "figure", "A8", "5.4", "12", "fairness-performance frontier"),
    ("dp_results.csv", "table", "A9", "5.5", "13", "Laplace DP error by group and epsilon"),
    ("fig_dp_error.png", "figure", "A9", "5.5", "13", "small groups pay more for privacy"),
    ("robustness.csv", "table", "A10", "6", "14", "claims under alternative choices"),
    ("robustness_summary.csv", "table", "A10", "6", "14", "claims hold in k/n variants"),
    ("mitigation_multiseed.csv", "table", "A12", "5.4 / 6", "12", "mitigation per split seed"),
    ("mitigation_multiseed_summary.csv", "table", "A12", "5.4 / 6", "12",
     "mean +- SD over seeds, paired change vs reference"),
    ("fig_mitigation_multiseed.png", "figure", "A12", "5.4", "12",
     "mitigation effect over repeated splits"),
]


def run() -> None:
    rows = []
    for f, kind, stage, sec, slide, what in MANIFEST:
        path = (C.FIGURES if kind == "figure" else C.TABLES) / f
        rows.append({"file": f, "kind": kind, "stage": stage, "report_section": sec,
                     "slide": slide, "shows": what, "exists": path.exists()})
    m = pd.DataFrame(rows)
    save_table(m, "manifest")
    missing = m[~m.exists]
    print(f"  manifest: {len(m) - len(missing)}/{len(m)} outputs present")
    if len(missing):
        print("  MISSING: " + ", ".join(missing.file))
