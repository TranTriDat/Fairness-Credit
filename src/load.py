"""A1 - Load the raw Excel file, validate its schema, build a data dictionary.

Why: everything downstream assumes a fixed schema. Failing loudly here is
cheaper than discovering a silently corrupted column in the fairness audit.
"""
import pandas as pd

from . import config as C
from .utils import save_table

PAY_COLS = [f"PAY_{k}" for k in range(1, 7)]
BILL_COLS = [f"BILL_AMT{k}" for k in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{k}" for k in range(1, 7)]
DEMO_COLS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
ALL_COLS = DEMO_COLS + PAY_COLS + BILL_COLS + PAYAMT_COLS + [C.TARGET]

DESCRIPTIONS = {
    "LIMIT_BAL": "Credit limit (NT$), individual + family/supplementary",
    "SEX": "1 = male, 2 = female",
    "EDUCATION": "1 = graduate school, 2 = university, 3 = high school, 4 = others "
                 "(0, 5, 6 undocumented)",
    "MARRIAGE": "1 = married, 2 = single, 3 = others (0 undocumented)",
    "AGE": "Age in years",
    C.TARGET: "Default payment next month (1 = yes)",
}
_MONTHS = {1: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}
for k, m in _MONTHS.items():
    DESCRIPTIONS[f"PAY_{k}"] = (f"Repayment status {m} 2005 (-2 no consumption, -1 paid duly, "
                                "0 revolving, 1..8 months delay)")
    DESCRIPTIONS[f"BILL_AMT{k}"] = f"Bill statement amount {m} 2005 (NT$)"
    DESCRIPTIONS[f"PAY_AMT{k}"] = f"Amount paid in {m} 2005 (NT$)"

SENSITIVE_RAW = {"SEX", "AGE", "EDUCATION", "MARRIAGE"}


class SchemaError(ValueError):
    pass


def read_excel(path=C.RAW_XLS) -> pd.DataFrame:
    """Read the UCI file. The real header is on the 2nd row (header=1)."""
    for engine in ("calamine", "xlrd"):
        try:
            return pd.read_excel(path, header=1, engine=engine)
        except ImportError:
            continue
    raise ImportError("Install python-calamine or xlrd to read the .xls file")


def standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns: PAY_0 -> PAY_1 (aligns month index with BILL_AMT1/PAY_AMT1)
    and the long target name -> 'default'. ID becomes the index."""
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": C.TARGET})
    return df.set_index("ID")


def validate_schema(df: pd.DataFrame, expected_rows: int | None = 30_000) -> None:
    """Raise SchemaError if the frame violates any documented constraint."""
    errors = []
    missing = set(ALL_COLS) - set(df.columns)
    if missing:
        raise SchemaError(f"missing columns: {sorted(missing)}")
    if expected_rows is not None and len(df) != expected_rows:
        errors.append(f"expected {expected_rows} rows, got {len(df)}")
    if df.index.duplicated().any():
        errors.append("duplicate IDs")
    if df[ALL_COLS].isna().any().any():
        errors.append("missing values present")
    non_int = [c for c in ALL_COLS if not pd.api.types.is_integer_dtype(df[c])]
    if non_int:
        errors.append(f"non-integer columns: {non_int}")
    checks = {
        "SEX in {1,2}": df["SEX"].isin([1, 2]).all(),
        "AGE in [18,100]": df["AGE"].between(18, 100).all(),
        "LIMIT_BAL > 0": (df["LIMIT_BAL"] > 0).all(),
        "PAY_k in [-2,9]": df[PAY_COLS].apply(lambda s: s.between(-2, 9)).all().all(),
        "PAY_AMT >= 0": (df[PAYAMT_COLS] >= 0).all().all(),
        "target in {0,1}": df[C.TARGET].isin([0, 1]).all(),
    }
    errors += [name for name, ok in checks.items() if not ok]
    if errors:
        raise SchemaError("; ".join(errors))


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ALL_COLS:
        s = df[c]
        rows.append({
            "variable": c, "description": DESCRIPTIONS.get(c, ""),
            "dtype": str(s.dtype), "min": s.min(), "max": s.max(),
            "n_unique": s.nunique(), "sensitive": c in SENSITIVE_RAW,
        })
    return pd.DataFrame(rows)


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    y = df[C.TARGET]
    return pd.DataFrame([
        ("rows (clients)", len(df)),
        ("feature columns", len(ALL_COLS) - 1),
        ("target column", C.TARGET),
        ("missing values", int(df.isna().sum().sum())),
        ("exact duplicate rows (ignoring ID)", int(df.duplicated().sum())),
        ("defaults (y=1)", int(y.sum())),
        ("default rate", round(float(y.mean()), 4)),
        ("source", "UCI ML Repository id 350 (Yeh & Lien, 2009), Taiwan, Apr-Sep 2005"),
    ], columns=["item", "value"])


def run() -> pd.DataFrame:
    C.ensure_dirs()
    df = standardise(read_excel())
    validate_schema(df)
    df.to_csv(C.RAW_CSV)
    save_table(data_dictionary(df), "data_dictionary")
    save_table(dataset_summary(df), "dataset_summary")
    print(f"  loaded {df.shape[0]} rows x {df.shape[1]} cols; schema OK")
    return df
