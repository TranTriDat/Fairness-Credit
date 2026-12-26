"""A2 (part 1) - Deterministic cleaning rules with a provenance log.

Every rule here is a fixed mapping that does NOT learn from the data, so it is
safe to apply before the train/test split. Anything that learns (scaling,
thresholds, ...) happens later and only on the training set.
"""
import numpy as np
import pandas as pd

from . import config as C
from .load import BILL_COLS, PAY_COLS, PAYAMT_COLS
from .utils import save_table

STATUS_MAP = {-2: "no_consumption", -1: "paid_duly", 0: "revolving"}


def signed_log(x):
    """sign(x) * log(1 + |x|): compresses heavy right tails, keeps negatives."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    log = []

    def record(rule, n, why):
        log.append({"rule": rule, "rows_affected": int(n), "rationale": why})

    # R1 - undocumented EDUCATION codes -> 4 ("others")
    m = df["EDUCATION"].isin([0, 5, 6])
    record("EDUCATION {0,5,6} -> 4 (others)", m.sum(),
           "codes 0/5/6 are undocumented; merged with the 123 code-4 rows -> 468 'others'")
    df.loc[m, "EDUCATION"] = 4

    # R2 - undocumented MARRIAGE code 0 -> 3 ("others")
    m = df["MARRIAGE"] == 0
    record("MARRIAGE 0 -> 3 (others)", m.sum(), "code 0 is undocumented")
    df.loc[m, "MARRIAGE"] = 3

    # R3 - decompose PAY_k into a categorical status and a numeric delay.
    # PAY mixes two kinds of information (account state vs months late), and
    # code 1 is almost absent in months 2-6, so it is not a clean ordinal.
    for k in range(1, 7):
        p = df[f"PAY_{k}"]
        df[f"status_{k}"] = p.map(STATUS_MAP).fillna("delayed")
        df[f"delay_{k}"] = p.clip(lower=0)
    record("PAY_k -> status_k (category) + delay_k = max(PAY_k, 0)", len(df),
           "PAY coding mixes state and delay; code 1 used inconsistently across months")

    # R4 - signed-log versions of money columns (outliers kept, not deleted)
    money = ["LIMIT_BAL"] + BILL_COLS + PAYAMT_COLS
    n_neg = int((df[BILL_COLS] < 0).any(axis=1).sum())
    for c in money:
        df[f"log_{c}"] = signed_log(df[c])
    record("money columns -> signed log", len(df),
           f"heavy right tails; {n_neg} clients have negative bills (overpayment) "
           "which are real, so values are transformed rather than removed")

    # R5 - group labels for fairness analysis
    df["sex"] = df["SEX"].map({1: "male", 2: "female"})
    df["age_group"] = pd.cut(df["AGE"], bins=C.AGE_BINS, labels=C.AGE_LABELS).astype(str)
    df["education"] = df["EDUCATION"].map(
        {1: "graduate", 2: "university", 3: "high_school", 4: "other"})
    record("add group labels sex / age_group / education", len(df),
           f"age bins {C.AGE_LABELS}")

    # R6 - exact duplicates are kept (no evidence they are errors)
    n_dup = int(df[[c for c in df.columns if c.isupper() or c == C.TARGET]]
                .duplicated().sum())
    record("exact duplicate rows kept", n_dup,
           "identical profiles (mostly all-zero activity) can be distinct clients")

    return df, pd.DataFrame(log)


def run() -> pd.DataFrame:
    df = pd.read_csv(C.RAW_CSV, index_col="ID")
    df, log = clean(df)
    df.to_csv(C.CLEAN_CSV)
    save_table(log, "cleaning_log")
    print(f"  cleaned: {len(log)} rules logged")
    return df
