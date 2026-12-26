"""A3 - Exploratory analysis and statistical inference.

Establishes the two facts the research questions rest on:
  (a) base rates differ across groups   -> precondition of the Kleinberg result (RQ2)
  (b) non-sensitive columns encode group membership (proxies) -> why dropping
      SEX/AGE ("unawareness") may not remove disparities (RQ1)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from . import config as C
from .load import BILL_COLS, PAY_COLS, PAYAMT_COLS
from .split import load_split
from .utils import save_table, savefig, set_style


# ------------------------------------------------------------- inference
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval: better coverage than Wald for proportions,
    especially in small groups or when p is far from 0.5."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def base_rate_table(df: pd.DataFrame, groups=("sex", "age_group", "education")) -> pd.DataFrame:
    rows = []
    for g in groups:
        ct = pd.crosstab(df[g], df[C.TARGET])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        for level, sub in df.groupby(g):
            k, n = int(sub[C.TARGET].sum()), len(sub)
            lo, hi = wilson_ci(k, n)
            rows.append({"attribute": g, "group": level, "n": n, "defaults": k,
                         "default_rate": k / n, "ci95_low": lo, "ci95_high": hi,
                         "chi2": chi2, "dof": dof, "p_value": p})
    return pd.DataFrame(rows)


def limit_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Credit limits were set by the bank's past decisions -> a window on
    historical bias. Non-parametric tests because LIMIT_BAL is very skewed."""
    rows = []
    for g in ["sex", "age_group", "education"]:
        samples = [s["LIMIT_BAL"].to_numpy() for _, s in df.groupby(g)]
        if len(samples) == 2:
            stat, p = stats.mannwhitneyu(*samples)
            test = "Mann-Whitney U"
        else:
            stat, p = stats.kruskal(*samples)
            test = "Kruskal-Wallis H"
        for level, s in df.groupby(g):
            rows.append({"attribute": g, "group": level,
                         "median_limit": s["LIMIT_BAL"].median(),
                         "mean_limit": s["LIMIT_BAL"].mean(),
                         "test": test, "statistic": stat, "p_value": p})
    return pd.DataFrame(rows)


# ----------------------------------------------------------- proxy test
FINANCIAL = ["LIMIT_BAL"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
PROXY_SETS = {"financial_only": FINANCIAL,
              "unaware_inputs": FINANCIAL + ["EDUCATION", "MARRIAGE"]}


def proxy_test(train: pd.DataFrame, seed: int = C.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Can a model recover a sensitive attribute from the columns an
    'unaware' model still sees? AUC 0.5 = no proxy; AUC >> 0.5 = strong proxy.
    Training data only, 5-fold CV."""
    targets = {"female": (train["sex"] == "female").astype(int),
               "age<=25": (train["age_group"] == "<=25").astype(int),
               "age>40": (train["age_group"] == ">40").astype(int)}
    cv = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed)
    rows, imps = [], []
    for set_name, cols in PROXY_SETS.items():
        X = train[cols]
        for tname, y in targets.items():
            clf = HistGradientBoostingClassifier(random_state=seed)
            aucs = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
            rows.append({"predictors": set_name, "target": tname, "auc_mean": aucs.mean(),
                         "auc_sd": aucs.std(ddof=1)})
            if set_name == "unaware_inputs":
                Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y,
                                                  random_state=seed)
                clf.fit(Xa, ya)
                pi = permutation_importance(clf, Xb, yb, scoring="roc_auc",
                                            n_repeats=5, random_state=seed)
                for c, m in zip(cols, pi.importances_mean):
                    imps.append({"target": tname, "feature": c, "auc_drop": m})
    imp = (pd.DataFrame(imps).sort_values(["target", "auc_drop"], ascending=[True, False])
           .groupby("target").head(5))
    return pd.DataFrame(rows), imp


# --------------------------------------------------------- PCA / k-means
def pca_analysis(train: pd.DataFrame, seed: int = C.SEED):
    cols = (["log_LIMIT_BAL"] + [f"log_{c}" for c in BILL_COLS + PAYAMT_COLS]
            + [f"delay_{k}" for k in range(1, 7)])
    Z = StandardScaler().fit_transform(train[cols])
    pca = PCA(random_state=seed).fit(Z)
    scree = pd.DataFrame({"component": np.arange(1, len(cols) + 1),
                          "explained_var": pca.explained_variance_ratio_,
                          "cumulative": np.cumsum(pca.explained_variance_ratio_)})
    return scree, pca.transform(Z)[:, :2], Z


def kmeans_segments(Z: np.ndarray, seed: int = C.SEED, ks=range(2, 9)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(5000, len(Z)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette_5k_sample": silhouette_score(Z[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- plots
def plot_base_rates(br: pd.DataFrame) -> None:
    attrs = ["sex", "age_group", "education"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    overall = br.groupby("attribute").apply(
        lambda d: d["defaults"].sum() / d["n"].sum(), include_groups=False).iloc[0]
    for ax, a in zip(axes, attrs):
        order = {"sex": ["female", "male"], "age_group": C.AGE_LABELS,
                 "education": ["graduate", "university", "high_school", "other"]}[a]
        d = br[br.attribute == a].set_index("group").loc[order].reset_index()
        x = np.arange(len(d))
        err = np.vstack([d.default_rate - d.ci95_low, d.ci95_high - d.default_rate])
        ax.bar(x, d.default_rate, width=0.6, color=C.PALETTE[0])
        ax.errorbar(x, d.default_rate, yerr=err, fmt="none", ecolor=C.TEXT, lw=1, capsize=3)
        ax.axhline(overall, color=C.TEXT_2, lw=1, ls="--")
        ax.set_xticks(x, [f"{g}\n(n={n:,})" for g, n in zip(d.group, d.n)], fontsize=8)
        ax.set_title(f"{a}  (chi2 p = {d.p_value.iloc[0]:.1e})")
    axes[0].set_ylabel("default rate (95% Wilson CI)")
    axes[0].text(0.02, overall + 0.005, f"overall {overall:.1%}", color=C.TEXT_2,
                 fontsize=8, transform=axes[0].get_yaxis_transform())
    fig.suptitle("Base rates differ across groups", x=0.01, y=1.06, ha="left")
    savefig(fig, "fig_base_rates")


def plot_limit_by_group(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, a in zip(axes, ["sex", "age_group"]):
        levels = sorted(df[a].unique(), key=lambda v: C.AGE_LABELS.index(v)
                        if v in C.AGE_LABELS else v)
        data = [df.loc[df[a] == lv, "LIMIT_BAL"] / 1000 for lv in levels]
        bp = ax.boxplot(data, tick_labels=levels, showfliers=False, patch_artist=True,
                        medianprops={"color": C.TEXT})
        for patch in bp["boxes"]:
            patch.set_facecolor(C.PALETTE[0]); patch.set_alpha(0.35)
        ax.set_title(a)
    axes[0].set_ylabel("credit limit (NT$ thousand)")
    fig.suptitle("Credit limit by group: young clients receive much lower limits",
                 x=0.01, y=1.04, ha="left")
    savefig(fig, "fig_limit_by_group")


def plot_proxy(proxy: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    targets = list(dict.fromkeys(proxy.target))
    x = np.arange(len(targets))
    for i, (ps, d) in enumerate(proxy.groupby("predictors", sort=False)):
        d = d.set_index("target").loc[targets]
        ax.bar(x + (i - 0.5) * 0.36, d.auc_mean, width=0.34, yerr=d.auc_sd,
               color=C.PALETTE[i], label=ps, error_kw={"ecolor": C.TEXT, "lw": 1})
    ax.axhline(0.5, color=C.TEXT_2, ls="--", lw=1)
    ax.set_xticks(x, targets)
    ax.set_ylim(0.45, 1)
    ax.set_ylabel("CV ROC-AUC")
    ax.set_title("How well do non-sensitive columns predict group membership?")
    ax.legend(loc="upper left")
    savefig(fig, "fig_proxy_auc")


def plot_pca(scree, pcs, train) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    ax.bar(scree.component, scree.explained_var, color=C.PALETTE[0], width=0.7)
    ax.plot(scree.component, scree.cumulative, color=C.PALETTE[1], marker="o", ms=4,
            label="cumulative")
    ax.set_xlabel("component"); ax.set_ylabel("explained variance"); ax.legend()
    ax.set_title("PCA scree")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pcs), 4000, replace=False)
    for ax, col, title in [(axes[1], C.TARGET, "PC1-PC2 by default"),
                           (axes[2], "age_group", "PC1-PC2 by age group")]:
        lab = train[col].to_numpy()[idx]
        levels = [0, 1] if col == C.TARGET else C.AGE_LABELS
        for j, lv in enumerate(levels):
            m = lab == lv
            ax.scatter(pcs[idx][m, 0], pcs[idx][m, 1], s=8, alpha=0.45, color=C.PALETTE[j],
                       label=str(lv), edgecolors="none")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title(title)
        ax.legend(markerscale=2)
    savefig(fig, "fig_pca")


def run() -> None:
    set_style()
    df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    train, _ = load_split(df)
    br = base_rate_table(df)
    save_table(br.round({"default_rate": 4, "ci95_low": 4, "ci95_high": 4, "chi2": 2}), "base_rates")
    plot_base_rates(br)
    lim = limit_by_group(df)
    save_table(lim, "limit_by_group")
    plot_limit_by_group(df)
    proxy, imp = proxy_test(train)
    save_table(proxy.round(4), "proxy_auc")
    save_table(imp.round(4), "proxy_importance")
    plot_proxy(proxy)
    scree, pcs, Z = pca_analysis(train)
    save_table(scree.round(4), "pca_scree")
    plot_pca(scree, pcs, train)
    save_table(kmeans_segments(Z).round(4), "kmeans_silhouette")
    print("  EDA:\n" + proxy.round(3).to_string(index=False))
