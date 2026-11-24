"""운영 조건을 반영한 검증.

핵심 원칙: 시각 T 에 학습할 수 있는 주문은 'T 에 라벨이 확정된 주문'뿐이다.
2월 말 구매 주문 상당수는 3월 1일에 아직 배송 중이므로, 이를 학습에 쓰는 것은
미래 라벨을 미리 보는 것과 같다 (v0.1 의 oracle 학습이 이에 해당).
"""
import numpy as np
import pandas as pd

from . import config
from .evaluate import evaluate
from .realtime import label_known_mask


def train_mask_at(df, T, warmup=True):
    m = label_known_mask(df, T)
    if warmup:
        m &= df["order_purchase_timestamp"] >= config.WARMUP_END
    return m


def period_mask(df, start, end):
    ts = df["order_purchase_timestamp"]
    return (ts >= start) & (ts < end)


def rolling_cv(df, X, y, model_factories: dict, folds=config.CV_FOLDS):
    """폴드별 성능과 OOF 예측을 반환. model_factories: name -> callable(Xtr, ytr) -> fitted model."""
    rows, oof = [], []
    for start, end in folds:
        tr = train_mask_at(df, start)
        va = period_mask(df, start, end)
        for name, fit in model_factories.items():
            m = fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            r = evaluate(y[va], p, threshold=0.5)
            r.update(model=name, fold=start, n_train=int(tr.sum()), n_valid=int(va.sum()),
                     best_iter=getattr(m, "best_iter_", np.nan))
            rows.append(r)
            oof.append(pd.DataFrame({"model": name, "fold": start, "y": y[va].values, "p": p},
                                    index=X.index[va]))
    return pd.DataFrame(rows), pd.concat(oof)


def test_predictions(df, X, y, fit, protocol: str):
    """3월 테스트 예측.
    oracle : 2월 말까지 '모든' 라벨 사용 (v0.1 방식, 비교용 — 실제 운영에서는 불가능)
    static : 3/1 시점 확정 라벨로 한 번 학습 후 3월 전체 예측
    weekly : 매주 그 시점 확정 라벨로 재학습 후 다음 1주 예측
    """
    te = period_mask(df, config.TEST_START, config.TEST_END)
    p = pd.Series(np.nan, index=X.index[te])
    if protocol == "oracle":
        tr = (df["order_purchase_timestamp"] < config.TEST_START) & (
            df["order_purchase_timestamp"] >= config.WARMUP_END)
        p[:] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    elif protocol == "static":
        tr = train_mask_at(df, config.TEST_START)
        p[:] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    elif protocol == "weekly":
        starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
        for s, e in zip(starts[:-1], starts[1:]):
            wk = period_mask(df, s, e)
            if wk.sum() == 0:
                continue
            tr = train_mask_at(df, s)
            p.loc[X.index[wk]] = fit(X[tr], y[tr]).predict_proba(X[wk])[:, 1]
    else:
        raise ValueError(protocol)
    return p


# ---------------------------------------------------------------------------
# 생존분석 모델용 (학습 표본 = 시점 T 이전 판단 주문 전체, 배송 중 주문은 중도절단)
# ---------------------------------------------------------------------------
def survival_cv(df, X, y, scenario, folds=config.CV_FOLDS):
    from .survival import SurvivalDelayModel
    rows, oof = [], []
    for start, end in folds:
        va = period_mask(df, start, end)
        m = SurvivalDelayModel(config.DECISION_COL[scenario], **config.SURVIVAL_SETTINGS[scenario]).fit(df, X, start)
        p = m.predict_late_proba(df, X[va])
        r = evaluate(y[va], p, threshold=0.5)
        r.update(model="survival_aft", fold=start, n_train=m.n_train_, n_censored=m.n_censored_,
                 n_valid=int(va.sum()))
        rows.append(r)
        oof.append(pd.DataFrame({"model": "survival_aft", "fold": start, "y": y[va].values, "p": p},
                                index=X.index[va]))
    return pd.DataFrame(rows), pd.concat(oof)


def survival_test_predictions(df, X, scenario, protocol, sample="censored", settings=None, extra_days=0):
    from .survival import SurvivalDelayModel
    te = period_mask(df, config.TEST_START, config.TEST_END)
    p = pd.Series(np.nan, index=X.index[te])
    st = settings or config.SURVIVAL_SETTINGS[scenario]
    mk = lambda: SurvivalDelayModel(config.DECISION_COL[scenario], sample=sample, **st)  # noqa: E731
    if protocol == "static":
        p[:] = mk().fit(df, X, config.TEST_START).predict_late_proba(df, X[te], extra_days)
    elif protocol == "weekly":
        starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
        for s, e in zip(starts[:-1], starts[1:]):
            wk = period_mask(df, s, e)
            if wk.sum():
                p.loc[X.index[wk]] = mk().fit(df, X, s).predict_late_proba(df, X[wk], extra_days)
    else:
        raise ValueError(protocol)
    return p


def rank_average(*scores, weights=None):
    """순위 (가중) 평균 앙상블 (0~1). 확률 수준은 생존 모델 값을 따로 쓴다."""
    from scipy.stats import rankdata
    w = np.ones(len(scores)) / len(scores) if weights is None else np.asarray(weights, dtype=float)
    return np.sum([wi * rankdata(s) / len(s) for wi, s in zip(w, scores)], axis=0) / w.sum()


def ensemble_score(p_lgb, p_surv, scenario):
    w = config.ENSEMBLE_LGB_WEIGHT[scenario]
    return rank_average(p_lgb, p_surv, weights=[w, 1 - w])


def rank_average_within(periods, *scores, weights=None):
    periods = np.asarray(periods)
    out = np.zeros(len(periods))
    for g in np.unique(periods):
        m = periods == g
        out[m] = rank_average(*[np.asarray(s)[m] for s in scores], weights=weights)
    return out
