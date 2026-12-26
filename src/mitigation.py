"""A8 - Bias mitigation (RQ3), targeting the equal-opportunity gap for
PRIMARY_ATTR (age group), on the 'unaware' feature set.

  pre-processing : reweighing (Kamiran & Calders 2012), w(a,y) = P(a)P(y)/P(a,y)
  in-processing  : logistic regression + lambda * sum_g (mean score of group g
                   among true defaulters - overall mean among defaulters)^2
                   -> a differentiable relaxation of equal opportunity
  post-processing: group-specific thresholds that equalise TPR, plus a path
                   that interpolates from the shared threshold (alpha=0) to
                   the fully equalised one (alpha=1)

Thresholds and lambdas are chosen/evaluated with OOF train scores; the test
set is only used to report results.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .evaluate import choose_threshold, load_preds, threshold_metrics
from .fairness import (apply_group_thresholds, bootstrap_gaps, fairness_gaps,
                       group_thresholds_for_target, rate_at)
from .features import X_y, build_preprocessor
from .models import make_pipeline
from .split import load_split
from .train import oof_scores
from .utils import load_json, save_table, savefig, set_style

LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BASE_MODELS = ["logreg", "hgb"]


# ------------------------------------------------------------ reweighing
def reweighing_weights(y, groups) -> np.ndarray:
    """Weights that make Y and A independent in the weighted training data."""
    df = pd.DataFrame({"y": np.asarray(y), "a": np.asarray(groups).astype(str)})
    p_a = df.a.value_counts(normalize=True)
    p_y = df.y.value_counts(normalize=True)
    p_ay = df.groupby(["a", "y"]).size() / len(df)
    return np.array([p_a[a] * p_y[y] / p_ay[(a, y)] for a, y in zip(df.a, df.y)])


# --------------------------------------------------- fairness-penalised LR
class FairLogisticRegression:
    """Binary logistic regression with class-balanced log-loss, L2 penalty
    and an equal-opportunity penalty. Fitted with L-BFGS on the analytic
    gradient. Groups are used in training only, never as an input feature."""

    def __init__(self, lam=0.0, C_reg=1.0):
        self.lam, self.C_reg = lam, C_reg

    def _unpack(self, theta):
        return theta[:-1], theta[-1]

    def fit(self, X, y, groups):
        X, y = np.asarray(X, float), np.asarray(y, int)
        g = np.asarray(groups).astype(str)
        n, d = X.shape
        v = compute_sample_weight("balanced", y)            # sums to n
        pos = y == 1
        masks = [(g == lv) & pos for lv in np.unique(g)]
        masks = [m for m in masks if m.sum() > 0]
        l2 = 1.0 / (self.C_reg * n)

        def f_and_grad(theta):
            w, b = self._unpack(theta)
            z = X @ w + b
            p = expit(z)
            eps = 1e-12
            loss = -np.mean(v * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
            r = v * (p - y) / n                               # d loss / d z
            gw, gb = X.T @ r + l2 * w, r.sum()
            loss += 0.5 * l2 * w @ w
            if self.lam > 0:
                dp = p * (1 - p)
                m_all = p[pos].mean()
                dm_all_w = X[pos].T @ dp[pos] / pos.sum()
                dm_all_b = dp[pos].mean()
                for m in masks:
                    diff = p[m].mean() - m_all
                    dmw = X[m].T @ dp[m] / m.sum() - dm_all_w
                    dmb = dp[m].mean() - dm_all_b
                    loss += self.lam * diff ** 2
                    gw += 2 * self.lam * diff * dmw
                    gb += 2 * self.lam * diff * dmb
            return loss, np.append(gw, gb)

        res = minimize(f_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": 2000})
        self.coef_, self.intercept_ = self._unpack(res.x)
        self.converged_ = res.success
        return self

    def predict_proba(self, X):
        p = expit(np.asarray(X, float) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])


def fair_lr_oof_and_test(train, test, attr, lam, C_reg, seed=C.SEED):
    X, y = X_y(train, "unaware")
    Xt, _ = X_y(test, "unaware")
    g = train[attr].to_numpy()
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed).split(X, y):
        pre = build_preprocessor("unaware").fit(X.iloc[tr])
        m = FairLogisticRegression(lam, C_reg).fit(pre.transform(X.iloc[tr]), y[tr], g[tr])
        oof[va] = m.predict_proba(pre.transform(X.iloc[va]))[:, 1]
    pre = build_preprocessor("unaware").fit(X)
    m = FairLogisticRegression(lam, C_reg).fit(pre.transform(X), y, g)
    return oof, m.predict_proba(pre.transform(Xt))[:, 1], m.converged_


# ---------------------------------------------------------------- scoring
def evaluate_config(method, base, param, y, s, yhat, test, attr):
    row = {"method": method, "base_model": base, "param": param,
           "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    row.update(threshold_metrics(y, yhat))
    g = bootstrap_gaps(y, yhat, test[attr])
    for metric in ["tpr_diff", "dp_diff", "ppv_diff", "eodds"]:
        row[metric] = g.loc[metric, "estimate"]
        row[f"{metric}_lo"] = g.loc[metric, "ci95_low"]
        row[f"{metric}_hi"] = g.loc[metric, "ci95_high"]
    other = [a for a in C.SENSITIVE_ATTRS if a != attr][0]
    row[f"tpr_diff_{other}"] = fairness_gaps(y, yhat, test[other])["tpr_diff"]
    return row


def pareto_flags(df, x="tpr_diff", y="f1"):
    """A point is Pareto-efficient if no other point has both lower gap and higher F1."""
    flags = []
    for _, r in df.iterrows():
        dominated = ((df[x] <= r[x]) & (df[y] >= r[y]) & ((df[x] < r[x]) | (df[y] > r[y]))).any()
        flags.append(not dominated)
    return flags


def run(attr: str = C.PRIMARY_ATTR) -> pd.DataFrame:
    set_style()
    thr = load_json(C.THRESHOLDS_JSON)
    best = load_json(C.BEST_PARAMS_JSON)
    train, test = load_split()
    y_te = test[C.TARGET].to_numpy()
    rows = []

    for base in BASE_MODELS:
        key = f"{base}_unaware"
        oof, te = load_preds(key, "oof"), load_preds(key, "test")
        t = thr[key]
        # baseline
        rows.append(evaluate_config("baseline", base, "", y_te, te.score.to_numpy(),
                                    (te.score >= t).astype(int).to_numpy(), test, attr))
        # post-processing path
        target = rate_at(oof[C.TARGET].to_numpy(), oof.score.to_numpy(), t, "tpr")
        eq = group_thresholds_for_target(oof[C.TARGET], oof.score, oof[attr], "tpr", target)
        for a in ALPHAS:
            gthr = {g: (1 - a) * t + a * eq[g] for g in eq}
            yhat = apply_group_thresholds(te.score, te[attr], gthr)
            rows.append(evaluate_config("post: group thresholds", base, f"alpha={a}", y_te,
                                        te.score.to_numpy(), yhat, test, attr))
        # pre-processing: reweighing (combined with the model's class balancing)
        X, y = X_y(train, "unaware")
        Xt, _ = X_y(test, "unaware")
        w = reweighing_weights(y, train[attr])
        pipe = make_pipeline(base, "unaware", params=best[key])
        oof_rw = oof_scores(pipe, X, y, base, extra_weight=w)
        pipe.fit(X, y, clf__sample_weight=w)
        s_rw = pipe.predict_proba(Xt)[:, 1]
        t_rw = choose_threshold(y, oof_rw)
        rows.append(evaluate_config("pre: reweighing", base, "", y_te, s_rw,
                                    (s_rw >= t_rw).astype(int), test, attr))
        print(f"  {base}: baseline / post / reweighing done")

    # in-processing (logistic only)
    C_reg = best["logreg_unaware"].get("clf__C", 1.0)
    y_tr = train[C.TARGET].to_numpy()
    for lam in LAMBDAS:
        oof_s, te_s, ok = fair_lr_oof_and_test(train, test, attr, lam, C_reg)
        t_l = choose_threshold(y_tr, oof_s)
        r = evaluate_config("in: fairness penalty", "logreg", f"lambda={lam:g}", y_te, te_s,
                            (te_s >= t_l).astype(int), test, attr)
        r["converged"] = ok
        rows.append(r)
        print(f"  in-processing lambda={lam:g}: dTPR={r['tpr_diff']:.3f} F1={r['f1']:.3f}")

    res = pd.DataFrame(rows)
    res["pareto_efficient"] = pareto_flags(res)
    res.insert(0, "attribute", attr)
    save_table(res.round(4), "mitigation_results")
    plot_pareto(res, attr)
    return res


def plot_pareto(res: pd.DataFrame, attr: str) -> None:
    methods = ["baseline", "pre: reweighing", "in: fairness penalty", "post: group thresholds"]
    markers = {"logreg": "o", "hgb": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, ycol, ylab in [(axes[0], "f1", "F1 at chosen threshold"),
                           (axes[1], "pr_auc", "PR-AUC (threshold-free)")]:
        for i, meth in enumerate(methods):
            for base, mk in markers.items():
                d = res[(res.method == meth) & (res.base_model == base)]
                if d.empty:
                    continue
                if meth == "baseline":   # drawn on top: alpha=0 of post-processing coincides
                    ax.plot(d.tpr_diff, d[ycol], marker=mk, ms=12, lw=0, color=C.PALETTE[i],
                            mec=C.TEXT, mew=1.2, zorder=5, label=f"{meth} ({base})")
                    continue
                ax.plot(d.tpr_diff, d[ycol], marker=mk, ms=8, color=C.PALETTE[i],
                        lw=1.5 if len(d) > 1 else 0,
                        mec="white", mew=1.5, label=f"{meth} ({base})")
                if meth.startswith("in:") and ycol == "f1":
                    for _, r in d.iterrows():
                        ax.annotate(r.param.replace("lambda=", "λ="), (r.tpr_diff, r.f1),
                                    textcoords="offset points", xytext=(5, 5), fontsize=9,
                                    color=C.TEXT_2)
        eff = res[res.pareto_efficient]
        if ycol == "f1":
            ax.scatter(eff.tpr_diff, eff.f1, s=170, facecolors="none", edgecolors=C.TEXT,
                       lw=1, label="Pareto-efficient")
        ax.set(xlabel=f"equal-opportunity gap dTPR by {attr} (test)", ylabel=ylab)
    # Legend below both panels: inside the axes it covered the HGB line.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    axes[0].set_title("Fairness-performance trade-off")
    axes[1].set_title("Post-processing leaves ranking quality unchanged")
    fig.suptitle("Bias mitigation on the unaware models", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    savefig(fig, "fig_pareto")
