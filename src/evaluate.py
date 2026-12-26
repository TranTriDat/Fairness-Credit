"""A6 - Evaluation and model selection.

* Decision threshold: chosen on OOF train scores to minimise expected cost
  (COST_FN * FN + COST_FP * FP); never on the test set.
* Test metrics: point estimate + 95% percentile bootstrap CI.
* Model comparison: paired bootstrap (same resampled rows for both models).
* Information criteria: AIC/BIC for near-unpenalised logistic variants.
* Main model: best OOF PR-AUC (not test) -> no selection on test.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline

from . import config as C
from .features import X_y, build_preprocessor
from .split import load_split
from .utils import save_json, save_table, savefig, set_style

THRESHOLD_GRID = np.round(np.arange(0.01, 0.995, 0.005), 3)


# ------------------------------------------------------------ thresholds
def confusion(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def expected_cost(y, yhat, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    tp, fp, fn, tn = confusion(y, yhat)
    return (cost_fn * fn + cost_fp * fp) / len(y)


def choose_threshold(y, s, cost_fn=C.COST_FN, cost_fp=C.COST_FP, grid=THRESHOLD_GRID):
    costs = [expected_cost(y, (s >= t).astype(int), cost_fn, cost_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


# --------------------------------------------------------------- metrics
def threshold_metrics(y, yhat):
    tp, fp, fn, tn = confusion(y, yhat)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / len(y),
            "cost_per_client": expected_cost(y, yhat)}


def all_metrics(y, s, t):
    m = {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
         "brier": brier_score_loss(y, s)}
    m.update(threshold_metrics(y, (s >= t).astype(int)))
    return m


def bootstrap_metrics(y, s, t, n_boot=C.N_BOOT, seed=C.SEED):
    """Percentile bootstrap CI for every metric."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    reps = [all_metrics(y[i], s[i], t)
            for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    reps = pd.DataFrame(reps)
    return reps.quantile(0.025), reps.quantile(0.975)


def paired_bootstrap_auc(y, s1, s2, metric=average_precision_score, n_boot=C.N_BOOT,
                         seed=C.SEED):
    rng = np.random.default_rng(seed)
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    diffs = np.array([metric(y[i], s1[i]) - metric(y[i], s2[i])
                      for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])
    p_two_sided = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return metric(y, s1) - metric(y, s2), *np.quantile(diffs, [0.025, 0.975]), min(p_two_sided, 1)


# ---------------------------------------------------------------- AIC/BIC
def information_criteria(train) -> pd.DataFrame:
    """Near-unpenalised, unweighted logistic fits so the likelihood is a real
    likelihood. One-hot drops the first level to avoid perfect collinearity."""
    rows = []
    for fs in ["raw_aware", "aware", "unaware"]:
        X, y = X_y(train, fs)
        pipe = Pipeline([("pre", build_preprocessor(fs, drop_first=True)),
                         ("clf", LogisticRegression(C=1e6, max_iter=5000))]).fit(X, y)
        p = pipe.predict_proba(X)[:, 1]
        ll = -log_loss(y, p, normalize=False)
        k = pipe["clf"].coef_.size + 1
        rows.append({"logistic_variant": fs, "n_params": k, "log_likelihood": ll,
                     "AIC": 2 * k - 2 * ll, "BIC": k * np.log(len(y)) - 2 * ll})
    out = pd.DataFrame(rows)
    out["dAIC"] = out.AIC - out.AIC.min()
    out["dBIC"] = out.BIC - out.BIC.min()
    return out


def odds_ratios(top: int = 15) -> pd.DataFrame:
    import joblib
    pipe = joblib.load(C.MODELS / "logreg_aware.joblib")
    names = pipe["pre"].get_feature_names_out()
    coef = pipe["clf"].coef_.ravel()
    df = pd.DataFrame({"feature": names, "coef": coef, "odds_ratio": np.exp(coef)})
    df["abs"] = df.coef.abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").head(top)


# ------------------------------------------------------------------ io
def load_preds(key: str, kind: str = "test") -> pd.DataFrame:
    return pd.read_csv(C.PREDICTIONS / f"{kind}_{key}.csv", index_col="ID")


def model_keys(include_dummy=True):
    return [f"{m}_{fs}" for fs in C.FEATURE_SETS for m in C.MODEL_NAMES
            if include_dummy or m != "dummy"]


# ---------------------------------------------------------------- plots
LABELS = {"dummy": "Dummy", "logreg": "Logistic", "hgb": "Gradient boosting", "mlp": "MLP"}


def plot_curves(fs: str = "aware") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, m in enumerate(C.MODEL_NAMES):
        d = load_preds(f"{m}_{fs}")
        y, s = d[C.TARGET], d.score
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=C.PALETTE[i], label=f"{LABELS[m]} ({roc_auc_score(y, s):.3f})")
        pr, rc, _ = precision_recall_curve(y, s)
        axes[1].plot(rc, pr, color=C.PALETTE[i],
                     label=f"{LABELS[m]} ({average_precision_score(y, s):.3f})")
        if m != "dummy":
            fp_, mp_ = calibration_curve(y, s, n_bins=10, strategy="quantile")
            axes[2].plot(mp_, fp_, marker="o", ms=4, color=C.PALETTE[i], label=LABELS[m])
    axes[0].plot([0, 1], [0, 1], color=C.TEXT_2, ls="--", lw=1)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test)")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (test)")
    axes[2].plot([0, 1], [0, 1], color=C.TEXT_2, ls="--", lw=1)
    axes[2].set(xlabel="mean predicted score", ylabel="observed default rate",
                title="Calibration (test)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(f"Model performance, feature set = {fs}  (legend: AUC)", x=0.01, ha="left")
    savefig(fig, f"fig_performance_{fs}")


def run() -> None:
    set_style()
    train, _ = load_split()
    thresholds, rows = {}, []
    for key in model_keys():
        oof, te = load_preds(key, "oof"), load_preds(key, "test")
        t = choose_threshold(oof[C.TARGET], oof.score.to_numpy())
        thresholds[key] = t
        y, s = te[C.TARGET].to_numpy(), te.score.to_numpy()
        point = all_metrics(y, s, t)
        lo, hi = bootstrap_metrics(y, s, t)
        m, fs = key.rsplit("_", 1)
        row = {"model": m, "feature_set": fs, "threshold": t,
               "oof_pr_auc": average_precision_score(oof[C.TARGET], oof.score)}
        for k, v in point.items():
            row[k] = v; row[f"{k}_lo"] = lo[k]; row[f"{k}_hi"] = hi[k]
        row.update({f"{k}@0.5": v for k, v in threshold_metrics(y, (s >= 0.5).astype(int)).items()
                    if k in ("recall", "f1", "accuracy")})
        rows.append(row)
        print(f"  {key:16s} t={t:.3f} PR-AUC={point['pr_auc']:.3f} F1={point['f1']:.3f}")
    perf = pd.DataFrame(rows)
    save_table(perf.round(4), "performance")

    # main model = best OOF PR-AUC among real models (selection without test data)
    cand = perf[perf.model != "dummy"]
    main = cand.loc[cand.oof_pr_auc.idxmax(), "model"]
    thresholds["_main_model"] = str(main)
    save_json(thresholds, C.THRESHOLDS_JSON)
    print(f"  main model (best OOF PR-AUC): {main}")

    # pairwise PR-AUC comparison on test, aware vs unaware and between models
    comps = []
    pairs = [(f"{a}_aware", f"{b}_aware") for a, b in
             [("hgb", "logreg"), ("hgb", "mlp"), ("mlp", "logreg")]]
    pairs += [(f"{m}_aware", f"{m}_unaware") for m in ["logreg", "hgb", "mlp"]]
    for a, b in pairs:
        da, db = load_preds(a), load_preds(b)
        for metric_name, fn in [("pr_auc", average_precision_score), ("roc_auc", roc_auc_score)]:
            d, lo, hi, p = paired_bootstrap_auc(da[C.TARGET], da.score, db.score, metric=fn)
            comps.append({"model_a": a, "model_b": b, "metric": metric_name, "diff_a_minus_b": d,
                          "ci95_low": lo, "ci95_high": hi, "p_bootstrap": p})
    save_table(pd.DataFrame(comps).round(4), "model_comparison")
    save_table(information_criteria(train).round(1), "aic_bic")
    save_table(odds_ratios().round(4), "odds_ratios_logreg_aware")
    for fs in C.FEATURE_SETS:
        plot_curves(fs)
