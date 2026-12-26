"""A12 - Bias mitigation (RQ3) re-evaluated over several train/test splits.

Why: on one split the test set holds only ~200 defaulters aged <=25, so the
equal-opportunity gap dTPR moves a lot from split to split (A10: claim C3
held in only 3/9 variants). Here every mitigation method is re-run on
MULTISEED_SEEDS splits and summarised as mean +- SD, plus the paired change
against a reference on the same split.

Per split (seed s), exactly the A8 protocol, on the 'unaware' feature set:
  * new stratified 80/20 split with seed s; CV folds and model seeds also s
  * baseline       : logreg and hgb with the hyper-parameters tuned in A5
                     (no re-tuning, as in A10), threshold minimising
                     5*FN + 1*FP on OOF train scores
  * post-processing: group thresholds equalising TPR on OOF (alpha = 1)
  * pre-processing : reweighing (Kamiran & Calders 2012)
  * in-processing  : FairLogisticRegression, lambda = 0 (reference) and
                     lambda = MULTISEED_LAMBDA
Test rows are only used to report. Gaps are measured for PRIMARY_ATTR
(age group); dTPR by sex is reported as a side effect.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .evaluate import choose_threshold, threshold_metrics
from .fairness import apply_group_thresholds, fairness_gaps, group_thresholds_for_target, rate_at
from .features import X_y
from .mitigation import fair_lr_oof_and_test, reweighing_weights
from .models import make_pipeline
from .split import make_split
from .train import oof_scores, train_one
from .utils import load_json, save_table, savefig, set_style

BASE_MODELS = ["logreg", "hgb"]
# (method, base_model, param) -> the row it is compared with on the same split
METHODS = [
    ("baseline", "logreg", ""), ("pre: reweighing", "logreg", ""),
    ("post: group thresholds", "logreg", "alpha=1.0"),
    ("in: fairness penalty", "logreg", "lambda=0"),
    ("in: fairness penalty", "logreg", f"lambda={C.MULTISEED_LAMBDA:g}"),
    ("baseline", "hgb", ""), ("pre: reweighing", "hgb", ""),
    ("post: group thresholds", "hgb", "alpha=1.0"),
]
REFERENCE = {m: ("baseline", m[1], "") for m in METHODS}
REFERENCE[METHODS[4]] = METHODS[3]          # penalty lambda=10 vs lambda=0 (same optimiser)
METRICS = ["roc_auc", "pr_auc", "f1", "recall", "precision", "tpr_diff", "dp_diff",
           "ppv_diff", "tpr_diff_sex"]


def score_row(y, s, yhat, test, attr) -> dict:
    """Point estimates only: the split-to-split spread is the uncertainty here."""
    row = {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    row.update(threshold_metrics(y, yhat))
    g = fairness_gaps(y, yhat, test[attr])
    row.update({k: g[k] for k in ["tpr_diff", "dp_diff", "ppv_diff"]})
    row["tpr_diff_sex"] = fairness_gaps(y, yhat, test["sex"])["tpr_diff"]
    return row


def run_seed(df, seed, best, attr=C.PRIMARY_ATTR) -> list[dict]:
    tr_idx, te_idx = make_split(df, seed=seed)
    train, test = df.loc[tr_idx], df.loc[te_idx]
    X, y = X_y(train, "unaware")
    Xt, y_te = X_y(test, "unaware")
    y, y_te = np.asarray(y), np.asarray(y_te)
    info = {"seed": seed, "n_test_defaulters_le25":
            int(((test[attr] == C.AGE_LABELS[0]) & (test[C.TARGET] == 1)).sum())}
    rows = []

    def add(method, base, param, s, yhat):
        rows.append({**info, "method": method, "base_model": base, "param": param,
                     **score_row(y_te, s, yhat, test, attr)})

    for base in BASE_MODELS:
        key = f"{base}_unaware"
        _, _, _, oof, s = train_one(base, "unaware", train, test, seed=seed,
                                    params=best[key], tune=False)
        t = choose_threshold(y, oof)
        add("baseline", base, "", s, (s >= t).astype(int))
        # post-processing: equal-TPR group thresholds chosen on OOF (alpha = 1)
        target = rate_at(y, oof, t, "tpr")
        eq = group_thresholds_for_target(y, oof, train[attr], "tpr", target)
        add("post: group thresholds", base, "alpha=1.0", s,
            apply_group_thresholds(s, test[attr], eq))
        # pre-processing: reweighing
        w = reweighing_weights(y, train[attr])
        pipe = make_pipeline(base, "unaware", seed, params=best[key])
        oof_rw = oof_scores(pipe, X, y, base, seed=seed, extra_weight=w)
        pipe.fit(X, y, clf__sample_weight=w)
        s_rw = pipe.predict_proba(Xt)[:, 1]
        add("pre: reweighing", base, "", s_rw, (s_rw >= choose_threshold(y, oof_rw)).astype(int))

    C_reg = best["logreg_unaware"].get("clf__C", 1.0)
    for lam in [0.0, C.MULTISEED_LAMBDA]:
        oof_s, te_s, ok = fair_lr_oof_and_test(train, test, attr, lam, C_reg, seed=seed)
        add("in: fairness penalty", "logreg", f"lambda={lam:g}", te_s,
            (te_s >= choose_threshold(y, oof_s)).astype(int))
        rows[-1]["converged"] = ok
    return rows


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    """Mean +- SD over seeds, and the paired change against the reference row
    on the same split (mean, SD, 95% t-interval). 'success' uses the A10 C3
    rule: dTPR cut by >= 50% at an F1 cost <= 0.03."""
    key = ["method", "base_model", "param"]
    res = res.set_index(key + ["seed"]).sort_index()
    out = []
    for m in METHODS:
        cur = res.loc[m]
        ref = res.loc[REFERENCE[m]].reindex(cur.index)
        n = len(cur)
        row = dict(zip(key, m))
        row.update({"reference": " / ".join(p for p in REFERENCE[m] if p), "n_seeds": n})
        for c in METRICS:
            row[f"{c}_mean"], row[f"{c}_sd"] = cur[c].mean(), cur[c].std(ddof=1)
        for c in ["tpr_diff", "f1", "roc_auc"]:
            d = cur[c] - ref[c]
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            row[f"change_{c}_mean"], row[f"change_{c}_sd"] = d.mean(), d.std(ddof=1)
            row[f"change_{c}_lo"], row[f"change_{c}_hi"] = d.mean() - half, d.mean() + half
        ok = (cur.tpr_diff <= 0.5 * ref.tpr_diff) & (ref.f1 - cur.f1 <= 0.03)
        row["success_seeds"] = f"{int(ok.sum())}/{n}" if REFERENCE[m] != m else ""
        out.append(row)
    return pd.DataFrame(out)


def run() -> pd.DataFrame:
    set_style()
    best = load_json(C.BEST_PARAMS_JSON)
    df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    rows = []
    for seed in C.MULTISEED_SEEDS:
        rows += run_seed(df, seed, best)
        print(f"  multiseed seed {seed} done", flush=True)
    res = pd.DataFrame(rows)
    res.insert(0, "attribute", C.PRIMARY_ATTR)
    save_table(res.round(4), "mitigation_multiseed")
    summ = summarise(res)
    save_table(summ.round(4), "mitigation_multiseed_summary")
    print(summ[["method", "base_model", "param", "tpr_diff_mean", "tpr_diff_sd", "f1_mean",
                "change_tpr_diff_mean", "change_f1_mean", "success_seeds"]]
          .round(3).to_string(index=False))
    plot_multiseed(res, summ)
    return res


def plot_multiseed(res: pd.DataFrame, summ: pd.DataFrame) -> None:
    """Dot plot: one faint dot per split, mean +- SD as a bar. Methods keep
    the colours of fig_pareto; the row labels carry identity as text."""
    colour = {"baseline": C.PALETTE[0], "pre: reweighing": C.PALETTE[1],
              "in: fairness penalty": C.PALETTE[2], "post: group thresholds": C.PALETTE[3]}
    labels = [f"{b}: {m}" + (f" ({p})" if p else "") for m, b, p in METHODS]
    ypos = np.arange(len(METHODS))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    panels = [(axes[0], "tpr_diff", f"dTPR by {C.PRIMARY_ATTR} (equal-opportunity gap, test)"),
              (axes[1], "f1", "F1 at the chosen threshold (test)")]
    for ax, col, xlab in panels:
        for yp, m in zip(ypos, METHODS):
            d = res[(res.method == m[0]) & (res.base_model == m[1]) & (res.param == m[2])]
            jitter = np.linspace(-0.15, 0.15, len(d))
            ax.plot(d[col], yp + jitter, "o", ms=4, color=colour[m[0]], alpha=0.45, lw=0)
            s = summ[(summ.method == m[0]) & (summ.base_model == m[1]) & (summ.param == m[2])].iloc[0]
            mu, sd = s[f"{col}_mean"], s[f"{col}_sd"]
            ax.plot([mu - sd, mu + sd], [yp, yp], color=C.TEXT, lw=2, solid_capstyle="round")
            ax.plot(mu, yp, "o", ms=9, color=colour[m[0]], mec="white", mew=2, zorder=5)
        n_hgb = sum(b == "hgb" for _, b, _ in METHODS)       # hgb rows sit at the bottom
        ax.axhline(n_hgb - 0.5, color=C.TEXT_2, lw=0.8)       # separates hgb from logreg
        ax.set_xlabel(xlab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, labels)
    axes[0].set_title(f"Gap: dots = {len(C.MULTISEED_SEEDS)} splits, bar = mean ± SD",
                      loc="left")
    axes[1].set_title("Performance cost", loc="left")
    fig.suptitle("Bias mitigation over repeated train/test splits (unaware models)",
                 x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "fig_mitigation_multiseed")
