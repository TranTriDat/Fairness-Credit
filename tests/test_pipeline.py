"""Unit tests. They use small synthetic data, so they run without the real
dataset and in a few seconds:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.clean import clean, signed_log
from src.eda import wilson_ci
from src.evaluate import choose_threshold, expected_cost
from src.fairness import (apply_group_thresholds, fairness_gaps, group_rates,
                          group_thresholds_for_target)
from src.features import X_y, add_engineered, build_preprocessor
from src.load import ALL_COLS, SchemaError, validate_schema
from src.mitigation import FairLogisticRegression, reweighing_weights
from src.multiseed import METHODS, summarise
from src.multiseed import METRICS as MULTISEED_METRICS
from src.privacy import laplace_count
from src.split import make_split


# ---------------------------------------------------------------- fixtures
def synthetic_raw(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "LIMIT_BAL": rng.integers(1, 50, n) * 10_000,
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], n),
        "MARRIAGE": rng.choice([0, 1, 2, 3], n),
        "AGE": rng.integers(21, 70, n),
    })
    for k in range(1, 7):
        df[f"PAY_{k}"] = rng.choice([-2, -1, 0, 1, 2, 3], n)
    for k in range(1, 7):
        df[f"BILL_AMT{k}"] = rng.integers(-1000, 200_000, n)
    for k in range(1, 7):
        df[f"PAY_AMT{k}"] = rng.integers(0, 20_000, n)
    df[C.TARGET] = (rng.random(n) < 0.25).astype(int)
    df.index = pd.Index(np.arange(1, n + 1), name="ID")
    return df[ALL_COLS]


@pytest.fixture
def raw():
    return synthetic_raw()


# ------------------------------------------------------------------ A1
def test_schema_accepts_valid(raw):
    validate_schema(raw, expected_rows=None)


@pytest.mark.parametrize("corrupt", [
    lambda d: d.assign(SEX=d.SEX.replace(2, 3)),
    lambda d: d.assign(AGE=d.AGE.astype(float).where(d.index > 5)),   # NaNs
    lambda d: d.drop(columns="PAY_3"),
    lambda d: d.assign(**{C.TARGET: d[C.TARGET] * 2}),
])
def test_schema_rejects_corruption(raw, corrupt):
    with pytest.raises(SchemaError):
        validate_schema(corrupt(raw), expected_rows=None)


# ------------------------------------------------------------------ A2
def test_cleaning_merges_undocumented_codes(raw):
    df, log = clean(raw)
    assert set(df.EDUCATION.unique()) <= {1, 2, 3, 4}
    assert set(df.MARRIAGE.unique()) <= {1, 2, 3}
    assert {"rule", "rows_affected", "rationale"} <= set(log.columns)


def test_pay_decomposition(raw):
    df, _ = clean(raw)
    for k in range(1, 7):
        assert (df[f"delay_{k}"] >= 0).all()
        delayed = raw[f"PAY_{k}"] >= 1
        assert (df.loc[delayed, f"status_{k}"] == "delayed").all()
        assert (df.loc[~delayed, f"delay_{k}"] == 0).all()


def test_signed_log_keeps_sign_and_order():
    x = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    y = signed_log(x)
    assert np.all(np.sign(y) == np.sign(x)) and np.all(np.diff(y) > 0)


def test_split_is_disjoint_and_stratified(raw):
    tr, te = make_split(raw, seed=1, test_size=0.25)
    assert len(set(tr) & set(te)) == 0
    assert len(tr) + len(te) == len(raw)
    assert abs(raw.loc[tr, C.TARGET].mean() - raw.loc[te, C.TARGET].mean()) < 0.05


# ------------------------------------------------------------------ A3
def test_wilson_ci_contains_p_and_matches_reference():
    lo, hi = wilson_ci(20, 100)
    assert lo < 0.2 < hi
    assert lo == pytest.approx(0.1333, abs=1e-3) and hi == pytest.approx(0.2888, abs=1e-3)


# ------------------------------------------------------------------ A4
def test_features_finite_and_no_sensitive_in_unaware(raw):
    df, _ = clean(raw)
    df = add_engineered(df)
    X, _ = X_y(df, "unaware")
    assert "SEX" not in X.columns and "AGE" not in X.columns
    Xt = build_preprocessor("unaware").fit_transform(X)
    assert np.isfinite(Xt).all()


# ------------------------------------------------------------------ A6
def test_threshold_minimises_cost():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    t = choose_threshold(y, s, cost_fn=5, cost_fp=1)
    assert expected_cost(y, (s >= t).astype(int), 5, 1) == 0


# ------------------------------------------------------------------ A7
def test_fairness_metrics_hand_computed():
    # group a: y=[1,1,0,0], yhat=[1,0,1,0] -> sel .5, TPR .5, FPR .5, PPV .5
    # group b: y=[1,0,0,0], yhat=[1,1,0,0] -> sel .5, TPR 1,  FPR 1/3, PPV .5
    y = [1, 1, 0, 0, 1, 0, 0, 0]
    yhat = [1, 0, 1, 0, 1, 1, 0, 0]
    g = ["a"] * 4 + ["b"] * 4
    r = group_rates(y, yhat, g)
    assert r.loc["a", "tpr"] == 0.5 and r.loc["b", "tpr"] == 1.0
    assert r.loc["b", "fpr"] == pytest.approx(1 / 3)
    gaps = fairness_gaps(y, yhat, g)
    assert gaps["dp_diff"] == 0 and gaps["di_ratio"] == 1
    assert gaps["tpr_diff"] == 0.5 and gaps["ppv_diff"] == 0
    assert gaps["eodds"] == 0.5


def test_group_thresholds_equalise_tpr():
    rng = np.random.default_rng(0)
    g = np.repeat(["a", "b"], 2000)
    y = (rng.random(4000) < np.where(g == "a", 0.2, 0.4)).astype(int)
    s = np.clip(0.5 * y + rng.normal(0.3, 0.2, 4000) + (g == "b") * 0.15, 0, 1)
    thr = group_thresholds_for_target(y, s, g, "tpr", target=0.7)
    gaps = fairness_gaps(y, apply_group_thresholds(s, g, thr), g)
    assert gaps["tpr_diff"] < 0.03


# ------------------------------------------------------------------ A8
def test_reweighing_makes_label_independent_of_group():
    rng = np.random.default_rng(0)
    a = rng.choice(["x", "y"], 5000, p=[0.7, 0.3])
    y = (rng.random(5000) < np.where(a == "x", 0.15, 0.35)).astype(int)
    w = reweighing_weights(y, a)
    rate = lambda m: np.sum(w[m] * y[m]) / np.sum(w[m])  # noqa: E731
    assert rate(a == "x") == pytest.approx(rate(a == "y"), abs=1e-9)


def test_fair_logreg_penalty_reduces_score_gap():
    rng = np.random.default_rng(0)
    n = 3000
    g = rng.choice(["a", "b"], n)
    X = np.column_stack([rng.normal(size=n), (g == "b") + rng.normal(0, 0.3, n)])
    y = (rng.random(n) < 0.3).astype(int)
    def gap(m):
        p = m.predict_proba(X)[:, 1]
        return abs(p[(g == "a") & (y == 1)].mean() - p[(g == "b") & (y == 1)].mean())
    assert gap(FairLogisticRegression(lam=50).fit(X, y, g)) < gap(FairLogisticRegression(0).fit(X, y, g))


# ------------------------------------------------------------------ A9
def test_laplace_noise_has_correct_variance():
    rng = np.random.default_rng(0)
    eps = 0.5
    noise = laplace_count(np.zeros(200_000), eps, rng)
    assert noise.mean() == pytest.approx(0, abs=0.02)
    assert noise.var() == pytest.approx(2 / eps ** 2, rel=0.03)


# ----------------------------------------------------------------- A12
def test_multiseed_summary_paired_change_and_success():
    """Two seeds, hand-set gaps: post-processing halves dTPR on seed 1 only."""
    rows = []
    for seed, base_gap, post_gap in [(1, 0.10, 0.04), (2, 0.08, 0.06)]:
        for m in METHODS:
            gap = post_gap if m == ("post: group thresholds", "logreg", "alpha=1.0") else base_gap
            rows.append({"seed": seed, "method": m[0], "base_model": m[1], "param": m[2],
                         **{c: 0.5 for c in MULTISEED_METRICS}, "tpr_diff": gap})
    s = summarise(pd.DataFrame(rows)).set_index(["method", "base_model", "param"])
    post = s.loc[("post: group thresholds", "logreg", "alpha=1.0")]
    assert post.tpr_diff_mean == pytest.approx(0.05)
    assert post.change_tpr_diff_mean == pytest.approx(-0.04)   # mean of -0.06 and -0.02
    assert post.change_f1_mean == pytest.approx(0.0)
    assert post.success_seeds == "1/2"
    assert s.loc[("baseline", "logreg", "")].success_seeds == ""


def test_multiseed_seed42_reproduces_a8():
    """Seed 42 is the main split, so A12 must reproduce A8 exactly."""
    a12_path, a8_path = C.TABLES / "mitigation_multiseed.csv", C.TABLES / "mitigation_results.csv"
    if not (a12_path.exists() and a8_path.exists()):
        pytest.skip("run `python run_all.py --stage mitigation multiseed` first")
    key = ["method", "base_model", "param"]
    a12 = pd.read_csv(a12_path).fillna({"param": ""})
    a8 = pd.read_csv(a8_path).fillna({"param": ""})
    m = a12[a12.seed == C.SEED].merge(a8, on=key, suffixes=("", "_a8"))
    assert len(m) == len(METHODS)
    for c in ["roc_auc", "f1", "tpr_diff", "dp_diff", "ppv_diff", "tpr_diff_sex"]:
        assert np.allclose(m[c], m[f"{c}_a8"], atol=1e-4), c


# ------------------------------------------------------- report tables
def _load_make_tables():
    import importlib.util
    path = C.ROOT / "report" / "make_tables.py"
    spec = importlib.util.spec_from_file_location("make_tables", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_number_formatting():
    mt = _load_make_tables()
    assert mt.num(0.0455) == "0.046"          # half-up on the CSV digits, not on binary floats
    assert mt.num(-0.0155) == "$-$0.016"
    assert mt.num(-0.0004) == "0.000"         # no "-0.000"
    assert mt.pct(0.2078) == r"20.8\%"
    assert mt.num(float("nan")) == "--"
    assert mt.tex("PAY_k -> x <=25 >40") == r"PAY\_k $\rightarrow$ x $\leq$25 $>$40"


def test_report_tables_match_csv(tmp_path):
    """Every generated table exists, and the performance table carries the CSV values."""
    if not (C.TABLES / "performance.csv").exists():
        pytest.skip("run the pipeline first")
    from decimal import ROUND_HALF_UP, Decimal
    mt = _load_make_tables()
    mt.OUT = tmp_path
    made = mt.main()
    assert len(made) == len(mt.TABLES)
    assert all((tmp_path / f"{n}.tex").stat().st_size > 0 for n in made)
    tex = (tmp_path / "performance.tex").read_text(encoding="utf-8")
    for v in pd.read_csv(C.TABLES / "performance.csv")[["roc_auc", "pr_auc", "f1"]].to_numpy().ravel():
        assert str(Decimal(repr(float(v))).quantize(Decimal("0.001"), ROUND_HALF_UP)) in tex
