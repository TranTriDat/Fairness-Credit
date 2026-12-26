"""A7 - Fairness audit experiments (RQ1, RQ2).

1. Main audit: every model x {aware, unaware} x {sex, age_group}, gaps + CI.
2. Intersectional: sex x age_group group rates for the main model.
3. Kleinberg demonstration: with unequal base rates, equalising one criterion
   (via group thresholds) leaves the others unequal.
4. Counterfactual flip: change SEX (or AGE) and count changed decisions.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .evaluate import load_preds, model_keys
from .fairness import (apply_group_thresholds, bootstrap_gaps, fairness_gaps,
                       group_rates, group_thresholds_for_target, rate_at)
from .features import X_y
from .split import load_split
from .utils import load_json, save_table, savefig, set_style

ATTR_ORDER = {"sex": ["female", "male"], "age_group": C.AGE_LABELS}


def main_audit(thr: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    gap_rows, rate_rows = [], []
    for key in model_keys(include_dummy=False):
        d = load_preds(key)
        y, yhat = d[C.TARGET].to_numpy(), (d.score >= thr[key]).astype(int).to_numpy()
        m, fs = key.rsplit("_", 1)
        for attr in C.SENSITIVE_ATTRS:
            g = bootstrap_gaps(y, yhat, d[attr])
            for metric, r in g.iterrows():
                gap_rows.append({"model": m, "feature_set": fs, "attribute": attr,
                                 "metric": metric, **r.to_dict()})
            gr = group_rates(y, yhat, d[attr], d.score).reset_index()
            gr.insert(0, "attribute", attr); gr.insert(0, "feature_set", fs)
            gr.insert(0, "model", m)
            rate_rows.append(gr)
    return pd.DataFrame(gap_rows), pd.concat(rate_rows, ignore_index=True)


def intersectional(key: str, t: float) -> pd.DataFrame:
    d = load_preds(key)
    groups = d["sex"] + "|" + d["age_group"]
    out = group_rates(d[C.TARGET], (d.score >= t).astype(int), groups, d.score).reset_index()
    out["small_sample_warning"] = out.n < 300
    return out


# --------------------------------------------------------------- Kleinberg
def kleinberg_sweep(key: str, attr: str) -> pd.DataFrame:
    d = load_preds(key)
    rows = []
    for t in np.round(np.arange(0.05, 0.801, 0.01), 2):
        g = fairness_gaps(d[C.TARGET], (d.score >= t).astype(int), d[attr])
        rows.append({"threshold": t, **g})
    return pd.DataFrame(rows)


def kleinberg_policies(key: str, attr: str, t_shared: float) -> pd.DataFrame:
    """Four decision policies, thresholds chosen on OOF and evaluated on test:
       shared threshold, and group thresholds that equalise selection rate,
       TPR or PPV (each targeting the overall value at the shared threshold)."""
    oof, te = load_preds(key, "oof"), load_preds(key, "test")
    yo, so, go = oof[C.TARGET].to_numpy(), oof.score.to_numpy(), oof[attr].to_numpy()
    policies = {"shared threshold": {g: t_shared for g in np.unique(go.astype(str))}}
    for metric, label in [("selection_rate", "equalise selection rate (DP)"),
                          ("tpr", "equalise TPR (EO)"), ("ppv", "equalise PPV (PP)")]:
        target = rate_at(yo, so, t_shared, metric)
        policies[label] = group_thresholds_for_target(yo, so, go, metric, target)
    rows = []
    for label, thr in policies.items():
        yhat = apply_group_thresholds(te.score, te[attr], thr)
        g = bootstrap_gaps(te[C.TARGET], yhat, te[attr])
        row = {"attribute": attr, "policy": label,
               "thresholds": "; ".join(f"{k}={v:.3f}" for k, v in thr.items())}
        for metric in ["dp_diff", "tpr_diff", "ppv_diff"]:
            row[metric] = g.loc[metric, "estimate"]
            row[f"{metric}_lo"] = g.loc[metric, "ci95_low"]
            row[f"{metric}_hi"] = g.loc[metric, "ci95_high"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------- counterfactual
def counterfactual(thr: dict) -> pd.DataFrame:
    _, test = load_split()
    rows = []
    for m in [k for k in C.MODEL_NAMES if k != "dummy"]:
        key = f"{m}_aware"
        pipe = joblib.load(C.MODELS / f"{key}.joblib")
        X, _ = X_y(test, "aware")
        s0 = pipe.predict_proba(X)[:, 1]
        d0 = s0 >= thr[key]
        variants = {"flip SEX": X.assign(SEX=X["SEX"].map({"1": "2", "2": "1"})),
                    "AGE + 10 years": X.assign(AGE=X["AGE"] + 10),
                    "AGE - 10 years (min 21)": X.assign(AGE=(X["AGE"] - 10).clip(lower=21))}
        for name, Xv in variants.items():
            s1 = pipe.predict_proba(Xv)[:, 1]
            rows.append({"model": m, "intervention": name,
                         "decisions_changed_pct": 100 * np.mean((s1 >= thr[key]) != d0),
                         "mean_abs_score_change": np.mean(np.abs(s1 - s0)),
                         "max_abs_score_change": np.max(np.abs(s1 - s0))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def plot_gaps(gaps: pd.DataFrame) -> None:
    metrics = [("tpr_diff", "Equal opportunity gap (dTPR)"),
               ("dp_diff", "Demographic parity gap"), ("ppv_diff", "Predictive parity gap (dPPV)")]
    models = [m for m in C.MODEL_NAMES if m != "dummy"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey="row")
    for r, attr in enumerate(C.SENSITIVE_ATTRS):
        for c, (metric, title) in enumerate(metrics):
            ax = axes[r, c]
            x = np.arange(len(models))
            for j, fs in enumerate(C.FEATURE_SETS):
                d = (gaps[(gaps.attribute == attr) & (gaps.metric == metric)
                          & (gaps.feature_set == fs)].set_index("model").loc[models])
                err = np.vstack([d.estimate - d.ci95_low, d.ci95_high - d.estimate])
                ax.bar(x + (j - 0.5) * 0.38, d.estimate, width=0.36, color=C.PALETTE[j],
                       yerr=err, error_kw={"ecolor": C.TEXT, "lw": 1}, label=fs)
            ax.set_xticks(x, models)
            ax.set_title(f"{title}\nby {attr}", fontsize=9)
            if c == 0:
                ax.set_ylabel("gap (max - min), 95% CI")
    axes[0, 0].legend(title="features")
    fig.suptitle("Unawareness narrows sex gaps (weak proxies) but not age gaps (strong proxies)", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "fig_fairness_gaps")


def plot_kleinberg(sweeps: dict, policies: pd.DataFrame, t_shared: float, key: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    lines = [("dp_diff", "selection rate (DP)"), ("tpr_diff", "TPR (EO)"), ("ppv_diff", "PPV (PP)")]
    for r, attr in enumerate(C.SENSITIVE_ATTRS):
        ax = axes[r, 0]
        sw = sweeps[attr]
        for j, (col, lab) in enumerate(lines):
            ax.plot(sw.threshold, sw[col], color=C.PALETTE[j], label=lab)
        ax.axvline(t_shared, color=C.TEXT_2, ls="--", lw=1)
        ax.text(t_shared + 0.01, ax.get_ylim()[1] * 0.92, "cost-optimal t", fontsize=8,
                color=C.TEXT_2)
        ax.set(xlabel="shared threshold", ylabel="gap across groups",
               title=f"{attr}: no shared threshold zeroes all three gaps")
        ax.legend(fontsize=8)
        ax = axes[r, 1]
        p = policies[policies.attribute == attr].reset_index(drop=True)
        x = np.arange(len(p))
        for j, (col, lab) in enumerate(lines):
            err = np.vstack([p[col] - p[f"{col}_lo"], p[f"{col}_hi"] - p[col]])
            ax.bar(x + (j - 1) * 0.26, p[col], width=0.25, color=C.PALETTE[j], yerr=err,
                   error_kw={"ecolor": C.TEXT, "lw": 1}, label=lab)
        ax.set_xticks(x, [s.replace(" (", "\n(") for s in p.policy], fontsize=8)
        ax.set(ylabel="gap on test (95% CI)",
               title=f"{attr}: equalising one criterion leaves the others unequal")
    fig.suptitle(f"Kleinberg impossibility, empirically ({key})", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "fig_kleinberg")


def run() -> None:
    set_style()
    thr = load_json(C.THRESHOLDS_JSON)
    gaps, rates = main_audit(thr)
    save_table(gaps.round(4), "fairness_audit")
    save_table(rates.round(4), "fairness_group_rates")
    plot_gaps(gaps)

    main = thr["_main_model"]
    key = f"{main}_unaware"          # realistic deployment: sensitive inputs removed
    save_table(pd.concat([intersectional(f"{main}_{fs}", thr[f"{main}_{fs}"]).assign(feature_set=fs)
                          for fs in C.FEATURE_SETS]).round(4), "fairness_intersectional")

    sweeps = {a: kleinberg_sweep(key, a) for a in C.SENSITIVE_ATTRS}
    for a, sw in sweeps.items():
        save_table(sw.round(4), f"kleinberg_sweep_{a}")
    policies = pd.concat([kleinberg_policies(key, a, thr[key]) for a in C.SENSITIVE_ATTRS])
    save_table(policies.round(4), "kleinberg_policies")
    plot_kleinberg(sweeps, policies, thr[key], key)

    save_table(counterfactual(thr).round(4), "counterfactual_flip")
    summ = gaps[gaps.metric == "tpr_diff"].pivot_table(
        index=["model", "attribute"], columns="feature_set", values="estimate")
    print("  dTPR aware vs unaware:\n" + summ.round(3).to_string())
