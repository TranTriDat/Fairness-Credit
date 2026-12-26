# Fairness under Unequal Base Rates: Auditing Credit Default Models on Taiwanese Credit Card Data

CS531 Data Science (Yuan Ze University) - individual final project.

**Data:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009): 30,000 clients,
23 features + 1 binary target, Taiwan, Apr-Sep 2005. Default rate 22.1%.

**Research questions**
- **RQ1** How do default-prediction models differ across sex and age groups, and does
  removing SEX/AGE from the inputs ("fairness through unawareness") help?
- **RQ2** With unequal base rates, can demographic parity, equal opportunity and
  predictive parity hold at once? (Kleinberg et al. impossibility, empirically)
- **RQ3** What do pre-, in- and post-processing mitigation buy, and at what cost?
- **RQ4 (extension)** How does Laplace differential privacy affect group statistics?

## How to run
```bash
pip install -r requirements.txt          # Python 3.11+ (developed on 3.13)
python run_all.py                        # full pipeline, ~42 min on 2 CPU cores (A12 alone ~31 min)
python run_all.py --quick                # 200 bootstrap replicates instead of 1000
python run_all.py --from evaluate        # re-run a stage and everything after it
python -m pytest -q                      # 21 unit tests (one compares A12 with A8 outputs), ~15 s
python report/make_tables.py             # LaTeX tables for the report, from results/tables/*.csv
```
Put the original file at `data/raw/credit_default.xls` (it is never modified).
All randomness is seeded (`src/config.py`, SEED = 42).

## Pipeline
| Stage | Module | Purpose | Main outputs |
|---|---|---|---|
| A1 | `load.py` | read Excel, rename PAY_0->PAY_1, strict schema check | `data_dictionary`, `dataset_summary` |
| A2 | `clean.py`, `split.py` | fixed cleaning rules with provenance log; one stratified 80/20 split | `cleaning_log`, `split_summary` |
| A3 | `eda.py` | base rates + Wilson CI + chi2; credit limit by group; proxy test; PCA; k-means | `base_rates`, `proxy_auc`, `fig_base_rates`, `fig_proxy_auc` |
| A4 | `features.py` | utilisation, payment ratio, delay counts, trend; aware/unaware sets; leakage-safe preprocessor | `feature_table`, `feature_dimensions` |
| A5 | `models.py`, `train.py` | Dummy, logistic, gradient boosting, MLP x {aware, unaware}; CV tuning on PR-AUC; out-of-fold scores | `artifacts/` |
| A6 | `evaluate.py` | cost-based threshold on OOF; test metrics with bootstrap CIs; paired comparison; AIC/BIC | `performance`, `model_comparison`, `aic_bic`, `fig_performance_*` |
| A7 | `fairness.py`, `audit.py` | metrics implemented from scratch; aware vs unaware; intersectional; Kleinberg; counterfactual flip | `fairness_audit`, `kleinberg_policies`, `fig_fairness_gaps`, `fig_kleinberg` |
| A8 | `mitigation.py` | reweighing; fairness-penalised logistic regression (own L-BFGS implementation); group thresholds | `mitigation_results`, `fig_pareto` |
| A9 | `privacy.py` | Laplace mechanism on group default counts | `dp_results`, `fig_dp_error` |
| A10 | `robustness.py` | age binning, cost ratio, 5 extra split seeds | `robustness`, `robustness_summary` |
| A12 | `multiseed.py` | mitigation re-run on 10 split seeds (42, 1-9); mean +- SD and paired change vs a reference on the same split | `mitigation_multiseed`, `mitigation_multiseed_summary`, `fig_mitigation_multiseed` |
| A11 | `manifest.py` | maps every output to report section / slide; checks existence | `manifest` |

**Leakage rules.** Fixed cleaning rules run before the split; anything that learns
(scaling, encoding, thresholds, lambdas) is fitted on training data only. The test
set is used once, for reporting. Thresholds and the main model are chosen from
out-of-fold (OOF) training predictions.

## Key results (seed 42, test set n = 6,000)
- **Performance.** Gradient boosting is the main model (best OOF PR-AUC): test
  ROC-AUC 0.790 [0.775, 0.804], PR-AUC 0.582 [0.552, 0.610] (unaware). It beats
  logistic regression on PR-AUC by +0.032 [0.014, 0.048]. Dropping SEX/AGE costs no
  measurable accuracy for logistic regression or boosting.
- **Base rates differ** (all chi2 p < 1e-11): men 24.2% vs women 20.8%; age <=25 26.7%,
  26-40 20.3%, >40 23.9%.
- **Proxies.** From the inputs an unaware model still sees, age <=25 is predictable
  with AUC 0.85 (credit limit, marital status); sex only with AUC 0.60.
- **RQ1.** Unawareness roughly halves the sex gap in TPR (0.044 -> 0.022 for boosting)
  but leaves the age gap in place (0.072 -> 0.067), consistent with the proxy test.
  Holds in 8/9 robustness variants.
- **RQ2.** Group thresholds that equalise TPR by age push the PPV gap from 0.020 to
  0.056; equalising PPV pushes the selection-rate gap to 0.21. Holds in 8/9 variants.
- **RQ3.** On the seed-42 split, equal-TPR thresholds cut the age TPR gap from 0.067 to
  0.009 with no F1 loss; the fairness penalty (lambda 10-30) cuts it to 0.025-0.035 at
  <=0.007 ROC-AUC, but *raises* the sex TPR gap (0.002 -> 0.035). **Caveat:** across
  split seeds the post-processing gain is not stable (3/9 variants) because the test set
  holds only ~200 young defaulters, so TPR gaps have wide CIs.
- **RQ4.** At epsilon = 0.1 the released default rate of the smallest intersectional group
  (n = 57) has 138% mean relative error vs < 1% for groups above 3,000; error follows
  1 / (epsilon * n * p).

## Interpretation notes (Q&A)
- Gap CIs are percentile bootstrap intervals of max - min. Because max - min is
  never negative, the interval cannot contain 0 even when true parity holds; read a
  lower bound near 0 as "consistent with parity".
- Odds ratios of the logistic model are per 1 SD for numeric inputs; one-hot
  categories are not dropped (L2-regularised), so a category's coefficient is relative
  to the regularised mean of its siblings. AIC/BIC use a separate near-unpenalised fit
  with one category dropped.
- The data only contains approved card holders (selection bias), come from one bank in
  2005, and use the PAY codes inconsistently across months; see `cleaning_log.csv`.

## LLM declaration
See `LLM_LOG.md`. Claude (Anthropic, Opus 5.5) was used for planning and to draft the code;
every module must be read, run and verified by the author before submission.
