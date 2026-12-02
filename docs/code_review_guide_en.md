# Code Review Guide (English)

Thank you for reviewing our code. Comments and docs in the repo are mostly in Korean, so this page maps the core code in English and lists the questions we would most like feedback on. **Estimated time: 30–60 minutes.** Most of the time should go to the five core files in §3.

## 1. Task in one paragraph

The data is Olist (Brazilian marketplace) orders from Jan to Mar 2018: 20,627 delivered orders and 17 columns. We predict, **before delivery**, which orders will arrive after the date promised to the customer. An order is late when its delivery date is later than its estimated date (compared as dates). We score at two decision points:
- **A**: right after payment approval
- **B**: right after carrier handover

The main rule is to use **only information available at decision time**. The delivery timestamp may be used only to build labels.

Two things make this harder than standard classification:
- **Label latency.** An order's outcome is known only 2–4 weeks after purchase. Training on "all past outcomes" leaks future information. Training only on "orders already delivered" keeps only fast deliveries and underestimates delay (3.8% vs. the true 9.8% as of Mar 1).
- **Regime shift.** The weekly late rate went 3% → 26% → 12% within three months.

## 2. Our approach (what we'd like you to check)

| Idea | Where |
|---|---|
| **Survival model with right-censoring.** Orders still in transit at training time T are used as right-censored observations, with "duration > elapsed time". XGBoost AFT, log-normal. P(late) = 1 − Φ((ln τ − μ)/σ), where τ runs from decision time to the day after the promised date. This doubles the usable training data (5,619 → 12,129 orders as of Mar 1, excluding the Jan 1–7 warm-up week). | `src/survival.py` |
| **Classifier trained only on "matured" orders**, i.e., orders whose promised date has already passed at T. These outcomes are fully known, and the selection criterion is known at T. | `src/realtime.py: label_known_mask` |
| **Real-time lane features** computed only from *other* orders whose outcome was already known before the decision time. | `src/realtime.py: known_outcome_features` |
| **Ensemble.** Rank-weighted average of LightGBM and the survival model. Probabilities come from the survival model (better calibrated). | `src/validation.py: ensemble_score` |
| **In-transit re-scoring.** P(late \| not delivered yet) = S(τ)/S(e), with no retraining. | `src/pipeline.py: predict_in_transit` |
| **PromiseEngine: setting the promise date itself.** A quantile of the survival distribution (Salari et al. 2022, M&SOM). Adaptive Conformal Inference (Gibbs & Candès 2021) keeps on-time rate at 90%. Two extensions of our own: (1) "fast feedback", which updates ACI with the conditional late probability of unresolved promises instead of waiting 2–4 weeks; (2) per-region σ via censored MLE with shrinkage. | `src/promise.py` |

**Validation.**
- Weekly retraining.
- Rolling CV on Feb (3 weekly folds) for all selection.
- March (7,003 orders) used only for the final report.
- Adoption rules declared in advance: "better on all 3 folds + better mean log loss".

**Key March results.**
- Weekly ROC-AUC: A 0.723, B 0.753. The future-label upper bound for the same ensemble, not achievable in operation, is 0.760 (LightGBM alone: 0.737 weekly vs 0.758 with future labels).
- Top-10% precision at B: 51.5% (weekly average), which is 2.8× random.
- PromiseEngine: 93.0% on-time with a 30.1-day mean promise, and the worst region at 92.3%. The original Olist estimate was 81.0% / 22.7 days / 63.3%.

## 3. Core files (read in this order)

| # | File (lines) | What to look at |
|---|---|---|
| 1 | `src/survival.py` (120) | `survival_targets` (L43) builds interval labels [lower, upper] at cutoff T. `SurvivalDelayModel.fit` (L94) and `predict_late_proba` (L115). |
| 2 | `src/realtime.py` (125) | Leakage rules in the module docstring. `known_outcome_features` (L55) computes windowed stats over outcomes known strictly before each order's decision time, with shrinkage toward the global rate. `label_known_mask` (L109). |
| 3 | `src/pipeline.py` (194) | `mask_future` (L182) erases events after the cutoff to reproduce the operational state. `DelayRiskModel.fit/predict` and `predict_in_transit` (L123). |
| 4 | `src/validation.py` (129) | `rolling_cv` (L27), `survival_cv` (L76), `rank_average` / `ensemble_score` (L111–121). |
| 5 | `src/promise.py` (415) | `aci_promises` (L57) is the ACI loop: outcomes are revealed only at delivery or when the promise passes, with anti-windup. `PromiseEngine` (L111): `_estimate_group_scales` (L165), `update_soft` (L306), `soft_miss_estimate` (L344), `backtest_engine` (L370). |

Supporting files:
- `src/features.py`: feature engineering (distance, business days, holidays, rolling counts).
- `src/config.py`: all settings, with comments recording each adoption or rejection decision.
- `tests/`: 24 tests. Highlights:
  - `test_future_invariance_of_model`: deleting future events must not change predictions.
  - `test_own_delivery_never_used_as_feature`
  - `test_results_do_not_depend_on_input_row_order`
  - `test_aci_uses_only_revealed_outcomes`
  - three leakage tests on the real data, auto-skipped without it.

## 4. Questions we'd most like feedback on

**Survival model**
1. Is treating in-transit orders as right-censored at T valid here? The censoring time (T − decision time) is known for every order and independent of the outcome. But the dataset contains **only orders that were eventually delivered** (no cancellations). Does that conditioning bias the AFT fit, and how should we state the limitation?
2. We assume log-normal with a single σ. Per-order σ (NGBoost) overfit: CV AUC 0.722 → 0.697. Would a different AFT distribution (log-logistic, Weibull) or a simple heteroscedastic σ (by region) be worth testing?

**Leakage / validation**

3. Do you see any leakage path we missed? Candidates: real-time features, `mask_future`, how B's decision time is kept for scoring (`keep_ids`), or how the ensemble weight was chosen.
4. Selection uses only 3 weekly CV folds, and March has only 4 test weeks. Is our day-level block bootstrap (resampling days, 1,000×) a reasonable way to quantify uncertainty? Would you report anything else?

**PromiseEngine**

5. In `soft_miss_estimate`, the feedback signal for unresolved promises is the model's own conditional probability S(τ)/S(e). If μ is biased, the feedback inherits that bias. Is this circularity a real concern? Is there a standard way to blend model-based feedback with realized outcomes as they arrive?
6. `_estimate_group_scales` estimates per-region σ in-sample, using μ from the same fitted model, and keeps only the ratio to the overall σ. The absolute level is left to ACI. Is that defensible, or should σ_g come from out-of-sample residuals?

**Things we tried and rejected (in case you have ideas)**

7. Probability-level errors at regime transitions. Seven recalibration methods failed our "all folds" rule:
   - recency weighting
   - nowcast logit offset
   - soft-threshold shrinkage
   - time-intercept δ by censored MLE
   - a CUSUM-style gate
   - and variants of these

   Our diagnosis is that the trailing 2-week trend does not persist into the next week. Do you agree with that conclusion, or is there a method we should still try?

**General**

8. Code structure, readability, and anything that would make this easier to review or reuse.

## 5. Running the code

```bash
pip install -r requirements-lock.txt        # Python 3.13
python -m pytest -q                         # 24 tests; real-data leakage tests auto-skip without data
# with the competition data at data/raw/PKNU_2026_logistics.csv (not included in the repo):
make all                                    # reproduces every result in outputs/ and docs/figures/
python scripts/04_watchlist.py --date 2018-03-12   # daily risk list for one day
```

The full report (Korean) is `docs/report.md`. Figures in `docs/figures/` are readable without Korean. References are listed in `docs/literature.md`.
