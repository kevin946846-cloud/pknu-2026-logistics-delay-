"""방법론 검증 도구: 블록 부트스트랩, 주간 롤링 평가, 세그먼트 성능."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from .models import lgb_for
from .survival import SurvivalDelayModel
from .validation import ensemble_score, period_mask, train_mask_at


def within_week_percentile(scores, weeks):
    """주 안에서의 백분위로 변환 → 주별 순위 기준을 유지한 채 하나로 합쳐 평가할 수 있다."""
    s = pd.Series(np.asarray(scores, dtype=float))
    return s.groupby(np.asarray(weeks)).rank(pct=True).values


def top_k_flags(scores, weeks, k_rate=0.10):
    s = pd.Series(np.asarray(scores, dtype=float))
    return (s.groupby(np.asarray(weeks)).rank(ascending=False, pct=True) <= k_rate).values


def day_block_bootstrap(y, score_dict, weeks, days, n_boot=1000, k_rate=0.10, seed=config.SEED,
                        pairs=()):
    """일(day) 단위 블록 부트스트랩. 같은 날 주문끼리는 운송 상황을 공유해 독립이 아니므로
    주문이 아니라 '날'을 복원 추출한다. 반환: 지표별 점추정·95% CI, 쌍별 차이 CI와 단측 p."""
    y = np.asarray(y)
    pct = {k: within_week_percentile(v, weeks) for k, v in score_dict.items()}
    flags = {k: top_k_flags(v, weeks, k_rate) for k, v in score_dict.items()}
    day_idx = [np.flatnonzero(np.asarray(days) == d) for d in np.unique(days)]
    rng = np.random.default_rng(seed)

    def metrics(idx):
        out = {}
        for k in score_dict:
            out[(k, "auc")] = roc_auc_score(y[idx], pct[k][idx])
            f = flags[k][idx]
            out[(k, "p@10")] = y[idx][f].mean()
        return out

    point = metrics(np.arange(len(y)))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(day_idx), len(day_idx))
        boots.append(metrics(np.concatenate([day_idx[i] for i in pick])))
    boots = pd.DataFrame(boots)

    rows = []
    for (k, m), v in point.items():
        lo, hi = np.percentile(boots[(k, m)], [2.5, 97.5])
        rows.append({"score": k, "metric": m, "estimate": v, "ci_low": lo, "ci_high": hi})
    pair_rows = []
    for a, b in pairs:
        for m in ["auc", "p@10"]:
            d = boots[(a, m)] - boots[(b, m)]
            pair_rows.append({"comparison": f"{a} − {b}", "metric": m,
                              "diff": point[(a, m)] - point[(b, m)],
                              "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                              "p_one_sided": float((d <= 0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def weekly_rolling_scores(df, X_lgb, X_surv, scenario, week_starts, end, lgb_seed=None, surv_seed=None,
                          surv_settings=None):
    """주마다 그 시점 정보로 재학습 → 다음 1주 예측. LightGBM·생존·앙상블·규칙 점수 반환."""
    from .models import rule_fitter
    y = df["is_late"]
    dcol = config.DECISION_COL[scenario]
    st = dict(surv_settings or config.SURVIVAL_SETTINGS[scenario])
    if surv_seed is not None:
        st = {**st, "params": {**st.get("params", {}), "seed": surv_seed}}
    starts = list(week_starts) + [end]
    frames = []
    for s, e in zip(starts[:-1], starts[1:]):
        wk = period_mask(df, s, e)
        if not wk.sum():
            continue
        tr = train_mask_at(df, s)
        p_l = lgb_for(scenario, lgb_seed)(X_lgb[tr], y[tr]).predict_proba(X_lgb[wk])[:, 1]
        p_s = SurvivalDelayModel(dcol, **st).fit(df, X_surv, s).predict_late_proba(df, X_surv[wk])
        p_r = rule_fitter()(X_lgb[tr], y[tr]).predict_proba(X_lgb[wk])[:, 1]
        frames.append(pd.DataFrame({
            "week": s, "y": y[wk].values, "lightgbm": p_l, "survival_aft": p_s,
            "ensemble": ensemble_score(p_l, p_s, scenario), "rule_lane_rate": p_r}, index=X_lgb.index[wk]))
    return pd.concat(frames)


def segment_auc(y, pct_score, segments: dict):
    rows = []
    for name, seg in segments.items():
        for val in pd.unique(seg):
            m = np.asarray(seg) == val
            yy = np.asarray(y)[m]
            if m.sum() >= 150 and 0 < yy.sum() < m.sum():
                rows.append({"segment": name, "value": val, "n": int(m.sum()), "late_rate": yy.mean(),
                             "auc": roc_auc_score(yy, np.asarray(pct_score)[m])})
    return pd.DataFrame(rows)
