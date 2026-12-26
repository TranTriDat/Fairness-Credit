"""A4 - Engineered features and the leakage-safe preprocessor.

Row-wise features (ratios of a client's own columns) learn nothing from other
rows, so they can be computed on the full table. Scaling and one-hot encoding
DO learn (means, category lists) so they live in a ColumnTransformer that is
only ever fitted inside a Pipeline on training folds.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .utils import save_table

K = range(1, 7)


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    limit = df["LIMIT_BAL"].astype(float)
    for k in K:
        bill = df[f"BILL_AMT{k}"].astype(float)
        # utilisation of the credit line; clipped to keep extreme values sane
        df[f"util_{k}"] = (bill / limit).clip(-1, 5)
        # share of the bill actually paid; bill<=0 means nothing was owed
        df[f"pay_ratio_{k}"] = (df[f"PAY_AMT{k}"] / bill.clip(lower=1)).clip(0, 2)
    delays = df[[f"delay_{k}" for k in K]]
    df["n_delayed"] = (delays > 0).sum(axis=1)
    df["max_delay"] = delays.max(axis=1)
    df["recent_delay"] = df["delay_1"]
    # slope of utilisation over time: month 6 (Apr) = t-5 ... month 1 (Sep) = t0
    t = np.array([-5, -4, -3, -2, -1, 0], dtype=float)  # for k = 6..1
    u = df[[f"util_{k}" for k in range(6, 0, -1)]].to_numpy()
    tc = t - t.mean()
    df["util_trend"] = (u - u.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
    return df


# ---------------------------------------------------------- feature sets
RAW_NUM = (["log_LIMIT_BAL"] + [f"log_BILL_AMT{k}" for k in K]
           + [f"log_PAY_AMT{k}" for k in K] + [f"delay_{k}" for k in K])
ENG_NUM = ([f"util_{k}" for k in K] + [f"pay_ratio_{k}" for k in K]
           + ["n_delayed", "max_delay", "recent_delay", "util_trend"])
BASE_CAT = [f"status_{k}" for k in K] + ["EDUCATION", "MARRIAGE"]

FEATURE_SETS = {
    # sensitive attributes included as inputs
    "aware": {"num": RAW_NUM + ENG_NUM + ["AGE"], "cat": BASE_CAT + ["SEX"]},
    # "fairness through unawareness": SEX and AGE removed
    "unaware": {"num": RAW_NUM + ENG_NUM, "cat": BASE_CAT},
    # used only for the AIC/BIC comparison (no engineered features)
    "raw_aware": {"num": RAW_NUM + ["AGE"], "cat": BASE_CAT + ["SEX"]},
}


def columns(feature_set: str) -> list[str]:
    fs = FEATURE_SETS[feature_set]
    return fs["num"] + fs["cat"]


def build_preprocessor(feature_set: str, drop_first: bool = False) -> ColumnTransformer:
    fs = FEATURE_SETS[feature_set]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                        drop="first" if drop_first else None)
    return ColumnTransformer([("num", StandardScaler(), fs["num"]),
                              ("cat", ohe, fs["cat"])])


def X_y(df: pd.DataFrame, feature_set: str, target: str = "default"):
    X = df[columns(feature_set)].copy()
    for c in FEATURE_SETS[feature_set]["cat"]:
        X[c] = X[c].astype(str)   # treat codes as categories, not numbers
    return X, df[target].to_numpy()


def feature_table() -> pd.DataFrame:
    rows = []
    desc = {"util": "BILL_AMTk / LIMIT_BAL, clipped to [-1, 5]",
            "pay_ratio": "PAY_AMTk / max(BILL_AMTk, 1), clipped to [0, 2]",
            "n_delayed": "number of months with delay > 0",
            "max_delay": "largest monthly delay", "recent_delay": "delay in Sep 2005",
            "util_trend": "OLS slope of utilisation Apr->Sep",
            "log": "signed log of money column", "delay": "max(PAY_k, 0)",
            "status": "PAY_k state: no_consumption / paid_duly / revolving / delayed"}
    for c in FEATURE_SETS["aware"]["num"] + FEATURE_SETS["aware"]["cat"]:
        key = next((k for k in desc if c.startswith(k)), None)
        rows.append({"feature": c,
                     "type": "categorical" if c in FEATURE_SETS["aware"]["cat"] else "numeric",
                     "engineered": c in ENG_NUM,
                     "in_unaware": c in columns("unaware"),
                     "definition": desc.get(key, "original column")})
    return pd.DataFrame(rows)


def run() -> None:
    from . import config as C
    df = add_engineered(pd.read_csv(C.CLEAN_CSV, index_col="ID"))
    df.to_csv(C.CLEAN_CSV)   # engineered columns are row-wise -> safe to persist
    ft = feature_table()
    save_table(ft, "feature_table")
    from .split import load_split
    tr, _ = load_split(df)
    dims = []
    for fs in ["aware", "unaware"]:
        X, _ = X_y(tr, fs)
        Xt = build_preprocessor(fs).fit_transform(X)
        assert np.isfinite(Xt).all(), "non-finite values after preprocessing"
        dims.append({"feature_set": fs, "input_columns": X.shape[1],
                     "model_dimensions_after_encoding": Xt.shape[1]})
    save_table(pd.DataFrame(dims), "feature_dimensions")
    print(f"  features: {dims}")
