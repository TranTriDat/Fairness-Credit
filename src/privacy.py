"""A9 (extension) - Differential privacy for group statistics (RQ4).

Release the number of defaulters in each group with the Laplace mechanism.
A count query has sensitivity 1 (one person changes it by at most 1), so
adding Laplace(0, 1/epsilon) noise gives epsilon-DP for that count.
Assumption (stated in the report): group sizes n_g are public, so only the
default counts consume privacy budget.

Point of the experiment: the absolute noise is the same for every group, so
the RELATIVE error of the released rate is larger for small groups -> DP
imposes an unequal cost across groups.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .utils import save_table, savefig, set_style


def laplace_count(count, epsilon, rng, sensitivity=1.0):
    return count + rng.laplace(0.0, sensitivity / epsilon, size=np.shape(count))


def dp_group_rates(df, group_col, epsilons=C.DP_EPSILONS, reps=C.DP_REPS, seed=C.SEED):
    rng = np.random.default_rng(seed)
    g = df.groupby(group_col)[C.TARGET].agg(["sum", "count"])
    rows = []
    for eps in epsilons:
        noisy = laplace_count(np.tile(g["sum"].to_numpy(float), (reps, 1)), eps, rng)
        noisy = np.clip(noisy, 0, g["count"].to_numpy())        # post-processing is free
        rate_true = (g["sum"] / g["count"]).to_numpy()
        rate_dp = noisy / g["count"].to_numpy()
        rel_err = np.abs(rate_dp - rate_true) / rate_true
        for j, lv in enumerate(g.index):
            rows.append({"grouping": group_col, "group": lv, "n": int(g["count"].iloc[j]),
                         "epsilon": eps, "true_rate": rate_true[j],
                         "mean_abs_error": np.abs(rate_dp[:, j] - rate_true[j]).mean(),
                         "mean_rel_error": rel_err[:, j].mean(),
                         "p95_rel_error": np.quantile(rel_err[:, j], 0.95)})
    return pd.DataFrame(rows)


def plot_dp(res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, eps in enumerate(C.DP_EPSILONS):
        d = res[res.epsilon == eps].sort_values("n")
        ax.plot(d.n, 100 * d.mean_rel_error, marker="o", ms=6, lw=0, color=C.PALETTE[i],
                label=f"epsilon = {eps:g}", mec="white", mew=1)
        nn = np.geomspace(d.n.min(), d.n.max(), 50)
        # theory: E|Lap(1/eps)| = 1/eps -> rel error = 1/(eps * n * p), p ~ 0.22
        ax.plot(nn, 100 / (eps * nn * 0.22), color=C.PALETTE[i], lw=1, ls="--")
    ax.set(xscale="log", yscale="log", xlabel="group size n (log)",
           ylabel="mean relative error of released default rate (%)",
           title="Same privacy budget, unequal cost: small groups lose the most accuracy")
    ax.legend(fontsize=8)
    ax.text(0.02, 0.03, "dashed: theory 1 / (epsilon * n * 0.22)", transform=ax.transAxes,
            fontsize=8, color=C.TEXT_2)
    savefig(fig, "fig_dp_error")


def run() -> None:
    set_style()
    df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    df["sex_x_age"] = df["sex"] + "|" + df["age_group"]
    df["education_x_age"] = df["education"] + "|" + df["age_group"]
    res = pd.concat([dp_group_rates(df, g)
                     for g in ["sex", "age_group", "education", "sex_x_age", "education_x_age"]])
    save_table(res.round(5), "dp_results")
    plot_dp(res)
    worst = res[res.epsilon == 0.1].nlargest(3, "mean_rel_error")[["group", "n", "mean_rel_error"]]
    print("  DP worst groups at eps=0.1:\n" + worst.round(3).to_string(index=False))
