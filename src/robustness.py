"""A10 - Robustness of the main conclusions to arbitrary choices.

Variants:
  * split seed     : 5 alternative train/test splits (main model re-trained
                     with the tuned hyper-parameters, no re-tuning)
  * age binning    : {<=25, 26-40, >40} vs {<=30, >30}
  * cost ratio     : FN:FP = 3, 5 (base), 10

Claims checked in every variant (main model, attribute = age group):
  C1 unawareness does not remove the gap: dTPR(unaware) >= 50% of dTPR(aware)
  C2 Kleinberg: equalising TPR with group thresholds leaves dDP > 0.02 or dPPV > 0.02
  C3 post-processing (equal-TPR thresholds) cuts dTPR by >= 50% at an F1 cost <= 0.03
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C
from .evaluate import choose_threshold, load_preds, threshold_metrics
from .fairness import (apply_group_thresholds, fairness_gaps,
                       group_thresholds_for_target, rate_at)
from .split import make_split
from .train import pred_frame, train_one
from .utils import load_json, save_table


def age_groups(age, bins, labels):
    return pd.cut(age, bins=bins, labels=labels).astype(str).to_numpy()


def measure(preds: dict, main: str, bins, labels, cost_fn) -> dict:
    """preds[(feature_set, 'oof'|'test')] -> DataFrame with TARGET, score, AGE."""
    out = {}
    gaps = {}
    for fs in C.FEATURE_SETS:
        oof, te = preds[(fs, "oof")], preds[(fs, "test")]
        t = choose_threshold(oof[C.TARGET].to_numpy(), oof.score.to_numpy(), cost_fn=cost_fn)
        g_te = age_groups(te.AGE, bins, labels)
        yhat = (te.score >= t).astype(int).to_numpy()
        gaps[fs] = fairness_gaps(te[C.TARGET], yhat, g_te)
        out[f"pr_auc_{fs}"] = average_precision_score(te[C.TARGET], te.score)
        if fs == "unaware":
            base_f1 = threshold_metrics(te[C.TARGET].to_numpy(), yhat)["f1"]
            g_oof = age_groups(oof.AGE, bins, labels)
            target = rate_at(oof[C.TARGET].to_numpy(), oof.score.to_numpy(), t, "tpr")
            eq = group_thresholds_for_target(oof[C.TARGET], oof.score, g_oof, "tpr", target)
            yhat_eq = apply_group_thresholds(te.score, g_te, eq)
            g_eq = fairness_gaps(te[C.TARGET], yhat_eq, g_te)
            f1_eq = threshold_metrics(te[C.TARGET].to_numpy(), yhat_eq)["f1"]
            out.update({"dTPR_unaware": gaps[fs]["tpr_diff"], "dDP_unaware": gaps[fs]["dp_diff"],
                        "dPPV_unaware": gaps[fs]["ppv_diff"], "F1_unaware": base_f1,
                        "dTPR_eqTPR": g_eq["tpr_diff"], "dDP_eqTPR": g_eq["dp_diff"],
                        "dPPV_eqTPR": g_eq["ppv_diff"], "F1_eqTPR": f1_eq})
    out["dTPR_aware"] = gaps["aware"]["tpr_diff"]
    out["C1_unaware_keeps_gap"] = out["dTPR_unaware"] >= 0.5 * out["dTPR_aware"]
    out["C2_kleinberg"] = (out["dDP_eqTPR"] > 0.02) or (out["dPPV_eqTPR"] > 0.02)
    out["C3_post_processing_works"] = (out["dTPR_eqTPR"] <= 0.5 * out["dTPR_unaware"]
                                       and out["F1_unaware"] - out["F1_eqTPR"] <= 0.03)
    return out


def run() -> pd.DataFrame:
    thr = load_json(C.THRESHOLDS_JSON)
    best = load_json(C.BEST_PARAMS_JSON)
    main = thr["_main_model"]
    df = pd.read_csv(C.CLEAN_CSV, index_col="ID")
    base_preds = {(fs, k): load_preds(f"{main}_{fs}", k)
                  for fs in C.FEATURE_SETS for k in ("oof", "test")}
    rows = []

    def add(variant, value, preds, bins=C.AGE_BINS, labels=C.AGE_LABELS, cost=C.COST_FN):
        r = measure(preds, main, bins, labels, cost)
        rows.append({"variant": variant, "value": value, **r})

    add("base", f"seed={C.SEED}, bins={C.AGE_LABELS}, FN:FP={C.COST_FN:g}", base_preds)
    add("age binning", "<=30 / >30", base_preds, bins=[0, 30, 200], labels=["<=30", ">30"])
    for cost in [3.0, 10.0]:
        add("cost ratio", f"FN:FP={cost:g}", base_preds, cost=cost)
    for seed in [1, 2, 3, 4, 5]:
        tr_idx, te_idx = make_split(df, seed=seed)
        train, test = df.loc[tr_idx], df.loc[te_idx]
        preds = {}
        for fs in C.FEATURE_SETS:
            _, _, _, oof, te = train_one(main, fs, train, test, seed=seed,
                                         params=best[f"{main}_{fs}"], tune=False)
            preds[(fs, "oof")] = pred_frame(train, oof)
            preds[(fs, "test")] = pred_frame(test, te)
        add("split seed", f"seed={seed}", preds)
        print(f"  robustness seed {seed} done")

    res = pd.DataFrame(rows)
    res.insert(0, "main_model", main)
    save_table(res.round(4), "robustness")
    claims = [c for c in res.columns if c.startswith("C")]
    summary = pd.DataFrame({"claim": claims,
                            "holds_in": [f"{int(res[c].sum())}/{len(res)} variants" for c in claims]})
    save_table(summary, "robustness_summary")
    print(summary.to_string(index=False))
    return res
