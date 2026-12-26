"""A7 (core) - Group fairness metrics, implemented from scratch.

Notation (Class 15): Y = true label, Yhat = decision (1 = flagged as
likely defaulter), A = sensitive group.

  selection rate   P(Yhat=1 | A=a)              -> Demographic Parity
  TPR              P(Yhat=1 | Y=1, A=a)          -> Equal Opportunity
  FPR              P(Yhat=1 | Y=0, A=a)          -> (with TPR) Equalized Odds
  PPV              P(Y=1 | Yhat=1, A=a)          -> Predictive Parity

Gaps are max - min across groups (0 = parity); Disparate Impact is
min / max of selection rates (< 0.8 fails the "four-fifths rule").
All functions work for 2 or more groups.
"""
import numpy as np
import pandas as pd

from . import config as C

GAP_NAMES = ["dp_diff", "di_ratio", "tpr_diff", "fpr_diff", "eodds", "ppv_diff"]


def _counts(y, yhat, codes, n_groups):
    """Per-group TP, FP, FN, TN via bincount (fast, used inside the bootstrap)."""
    tp = np.bincount(codes, weights=(yhat == 1) & (y == 1), minlength=n_groups)
    fp = np.bincount(codes, weights=(yhat == 1) & (y == 0), minlength=n_groups)
    fn = np.bincount(codes, weights=(yhat == 0) & (y == 1), minlength=n_groups)
    tn = np.bincount(codes, weights=(yhat == 0) & (y == 0), minlength=n_groups)
    return tp, fp, fn, tn


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _rates(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    return {"n": n, "base_rate": _safe_div(tp + fn, n),
            "selection_rate": _safe_div(tp + fp, n), "tpr": _safe_div(tp, tp + fn),
            "fpr": _safe_div(fp, fp + tn), "ppv": _safe_div(tp, tp + fp)}


def _gaps(r):
    sel, tpr, fpr, ppv = r["selection_rate"], r["tpr"], r["fpr"], r["ppv"]
    rng = lambda v: np.nanmax(v) - np.nanmin(v)  # noqa: E731
    return {"dp_diff": rng(sel), "di_ratio": np.nanmin(sel) / np.nanmax(sel),
            "tpr_diff": rng(tpr), "fpr_diff": rng(fpr),
            "eodds": max(rng(tpr), rng(fpr)), "ppv_diff": rng(ppv)}


def encode(groups):
    cats, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return cats, codes


def group_rates(y, yhat, groups, score=None) -> pd.DataFrame:
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    cats, codes = encode(groups)
    r = _rates(*_counts(y, yhat, codes, len(cats)))
    out = pd.DataFrame(r, index=pd.Index(cats, name="group"))
    if score is not None:
        out["mean_score"] = pd.Series(np.asarray(score)).groupby(codes).mean().to_numpy()
    return out


def fairness_gaps(y, yhat, groups) -> dict:
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    cats, codes = encode(groups)
    return _gaps(_rates(*_counts(y, yhat, codes, len(cats))))


def bootstrap_gaps(y, yhat, groups, n_boot=C.N_BOOT, seed=C.SEED) -> pd.DataFrame:
    """Point estimate + 95% percentile CI for every gap."""
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    cats, codes = encode(groups)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        reps.append(_gaps(_rates(*_counts(y[i], yhat[i], codes[i], len(cats)))))
    reps = pd.DataFrame(reps)
    point = _gaps(_rates(*_counts(y, yhat, codes, len(cats))))
    return pd.DataFrame({"estimate": point, "ci95_low": reps.quantile(0.025),
                         "ci95_high": reps.quantile(0.975)})


# ------------------------------------------------ group-specific thresholds
def rate_at(y, s, t, metric):
    yhat = (s >= t).astype(int)
    if metric == "selection_rate":
        return yhat.mean()
    if metric == "tpr":
        return yhat[y == 1].mean() if (y == 1).any() else np.nan
    if metric == "ppv":
        return y[yhat == 1].mean() if yhat.any() else np.nan
    raise ValueError(metric)


def group_thresholds_for_target(y, s, groups, metric, target, grid=None) -> dict:
    """For each group choose the threshold whose `metric` is closest to
    `target`. Used to equalise one fairness criterion (post-processing)."""
    grid = np.round(np.arange(0.01, 0.995, 0.005), 3) if grid is None else grid
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups).astype(str)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        vals = np.array([rate_at(y[m], s[m], t, metric) for t in grid])
        out[g] = float(grid[int(np.nanargmin(np.abs(vals - target)))])
    return out


def apply_group_thresholds(s, groups, thr: dict):
    s, groups = np.asarray(s), np.asarray(groups).astype(str)
    t = np.array([thr[g] for g in groups])
    return (s >= t).astype(int)
