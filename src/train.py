"""A5 (part 2) - Tune, get out-of-fold predictions, refit, predict test.

Protocol (the test set is touched exactly once, at the end):
  1. GridSearchCV on train (stratified 5-fold), scored by PR-AUC.
  2. cross_val_predict with the best params -> out-of-fold (OOF) scores on
     train. OOF scores are what A6/A8 use to pick thresholds and lambdas.
  3. Refit on the full train set and score the test set.
"""
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from . import config as C
from .features import X_y
from .models import PARAM_GRIDS, fit_params, make_pipeline
from .split import load_split
from .utils import save_json, save_table, timer

GROUP_COLS = ["sex", "age_group", "education", "SEX", "AGE"]


def pred_frame(df, scores, fold=None):
    out = df[GROUP_COLS + [C.TARGET]].copy()
    out["score"] = scores
    if fold is not None:
        out["fold"] = fold
    return out


def oof_scores(pipe, X, y, name, seed=C.SEED, extra_weight=None):
    cv = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba",
                             params=fit_params(name, y, extra_weight))[:, 1]


def train_one(name, fs, train, test, seed=C.SEED, params=None, tune=True):
    """Returns (fitted_pipeline, best_params, cv_best_score, oof, test_scores)."""
    X, y = X_y(train, fs)
    Xt, _ = X_y(test, fs)
    cv = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed)
    best_score = None
    if tune and PARAM_GRIDS[name]:
        gs = GridSearchCV(make_pipeline(name, fs, seed), PARAM_GRIDS[name], cv=cv,
                          scoring=C.SELECTION_METRIC, n_jobs=2, refit=False)
        gs.fit(X, y, **fit_params(name, y))
        params, best_score = gs.best_params_, gs.best_score_
    params = params or {}
    pipe = make_pipeline(name, fs, seed, params)
    oof = oof_scores(pipe, X, y, name, seed)
    pipe.fit(X, y, **fit_params(name, y))
    return pipe, params, best_score, oof, pipe.predict_proba(Xt)[:, 1]


def run() -> None:
    C.ensure_dirs()
    train, test = load_split()
    rows, best = [], {}
    for fs in C.FEATURE_SETS:
        for name in C.MODEL_NAMES:
            key = f"{name}_{fs}"
            with timer(f"train {key}"):
                pipe, params, cvs, oof, te = train_one(name, fs, train, test)
            joblib.dump(pipe, C.MODELS / f"{key}.joblib")
            pred_frame(train, oof).to_csv(C.PREDICTIONS / f"oof_{key}.csv")
            pred_frame(test, te).to_csv(C.PREDICTIONS / f"test_{key}.csv")
            best[key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
            rows.append({"model": name, "feature_set": fs, "best_params": str(params),
                         "cv_pr_auc_best": cvs})
    save_json(best, C.BEST_PARAMS_JSON)
    save_table(pd.DataFrame(rows), "cv_results")
