"""A2 (part 2) - One fixed train/test split, saved to disk.

Stratifying on default x SEX keeps both the default rate and the group mix
stable in the test set, which makes group-level fairness metrics on test
more reliable. The split is saved so every later stage uses the same rows.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .utils import save_table


def make_split(df: pd.DataFrame, seed: int = C.SEED, test_size: float = C.TEST_SIZE):
    strata = df[C.TARGET].astype(str) + "_" + df["SEX"].astype(str)
    tr, te = train_test_split(df.index.to_numpy(), test_size=test_size,
                              stratify=strata, random_state=seed)
    return pd.Index(sorted(tr), name="ID"), pd.Index(sorted(te), name="ID")


def load_split(df: pd.DataFrame | None = None):
    """Return (train_df, test_df) using the saved indices."""
    if df is None:
        df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    tr = pd.read_csv(C.TRAIN_IDX)["ID"]
    te = pd.read_csv(C.TEST_IDX)["ID"]
    return df.loc[tr], df.loc[te]


def run() -> None:
    df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    tr, te = make_split(df)
    pd.Series(tr, name="ID").to_csv(C.TRAIN_IDX, index=False)
    pd.Series(te, name="ID").to_csv(C.TEST_IDX, index=False)
    summary = pd.DataFrame({
        "set": ["train", "test"],
        "rows": [len(tr), len(te)],
        "default_rate": [df.loc[tr, C.TARGET].mean(), df.loc[te, C.TARGET].mean()],
        "share_female": [(df.loc[tr, "SEX"] == 2).mean(), (df.loc[te, "SEX"] == 2).mean()],
    }).round(4)
    save_table(summary, "split_summary")
    print(f"  split: train={len(tr)} test={len(te)}")
