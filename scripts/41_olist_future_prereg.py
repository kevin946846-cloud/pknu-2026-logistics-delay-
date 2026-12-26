"""사전 등록 검증 (docs/preregistration_rq1.md): Olist 전체, 2018-04-02 ~ 08-27 매주 월요일 판단, 재튜닝 없음.

학습 규칙은 대회 생존 모델 그대로(워밍업 이후 판단 시점까지 확장 창, SURVIVAL_SETTINGS). 학습 표본 3종만 바꿈:
  censored(배송 중 = 중도절단) / delivered_only(도착만) / settled(예정일 경과만, 분류와 같은 표본)
+ known 분류: LightGBM, 예정일 경과 주문(라벨 확정)만, 대회 LightGBM 피처(시나리오별)와 같은 피처.
지표: 테스트 주 ROC-AUC, Brier, PCOC. 판단 시점 단위 쌍체 부트스트랩은 분석 셀에서.
이질성 H4: 직전 30일 대비 권역(customer_region)별 중앙 소요시간 비율의 표준편차(판단 시점까지 수령 완료 건).
"""
import os
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.data import add_label  # noqa: E402
from src.external import build_competition_format, load_tables  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.survival import SurvivalDelayModel, survival_targets  # noqa: E402

OUT = ROOT / "outputs"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
# 사전 등록 제외 규칙: 테스트 주문 50건 미만 또는 지연 5건 미만이면 제외. 민감도 분석에서만 환경변수로 바꾼다.
MIN_N = int(os.environ.get("OLIST_MIN_N", 50))
MIN_LATE = int(os.environ.get("OLIST_MIN_LATE", 5))
# 이어 돌리기용: 이 CSV 에 이미 있는 (시나리오, 판단 시점)은 건너뛴다.
SKIP = set()
if os.environ.get("OLIST_SKIP_CSV"):
    _k = pd.concat([pd.read_csv(f, usecols=["scenario", "tau"]) for f in os.environ["OLIST_SKIP_CSV"].split(",")])
    SKIP = set(zip(_k.scenario, _k.tau.astype(str)))
# 같은 피처 분류기만 더할 때: 이 CSV 에 있는 (시나리오, 판단 시점)은 AFT 를 다시 맞추지 않고 분류기만 계산한다.
CLF_ONLY = set()
# 건별 예측 저장(비용 시뮬레이션용)과 시나리오 선택. 둘 다 사전 등록 결과에는 영향이 없다.
PRED_OUT = os.environ.get("OLIST_PRED_OUT")
SCENARIOS = os.environ.get("OLIST_SCENARIOS", "AB")
if os.environ.get("OLIST_CLF_ONLY_CSV"):
    _k = pd.read_csv(os.environ["OLIST_CLF_ONLY_CSV"], usecols=["scenario", "tau"])
    CLF_ONLY = set(zip(_k.scenario, _k.tau.astype(str)))


def heterogeneity(df, region, tau):
    T = (df.order_delivered_customer_date - df.order_purchase_timestamp).dt.total_seconds() / 86400
    ts = df.order_purchase_timestamp
    done = df.order_delivered_customer_date < tau
    cur = (ts >= tau - pd.Timedelta(days=30)) & (ts < tau) & done
    prev = (ts >= tau - pd.Timedelta(days=60)) & (ts < tau - pd.Timedelta(days=30)) & done
    a = T[cur].groupby(region[cur]).median()
    b = T[prev].groupby(region[prev]).median()
    n = cur.groupby(region).sum()
    r = np.log((a / b).dropna())
    r = r[n.reindex(r.index).fillna(0) >= 30]
    return float(r.std()) if len(r) >= 3 else np.nan


def main(out_name="olist_future_prereg.csv"):
    OUT.mkdir(exist_ok=True)
    df = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    y = df.is_late.values
    starts = list(pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"))
    rows, preds_all, t0 = [], [], time.time()
    if os.environ.get("OLIST_RESUME") and (OUT / out_name).exists():  # 이어 돌리기
        rows = pd.read_csv(OUT / out_name).to_dict("records")
        SKIP.update({(r["scenario"], str(r["tau"])) for r in rows})
        if PRED_OUT and Path(PRED_OUT).exists():
            preds_all = [pd.read_parquet(PRED_OUT)]
    for sc in SCENARIOS:
        feats = build_features(df, sc, realtime=True)
        XS = feats[sum(feature_lists(sc, realtime=False, drop=DRIFT), [])]
        XL = feats[sum(feature_lists(sc, realtime=(sc == "B"), drop=DRIFT), [])]
        region = feats["customer_region"].astype(str)
        dcol = config.DECISION_COL[sc]
        st = config.SURVIVAL_SETTINGS[sc]
        for s in starts:
            if (sc, s.date().isoformat()) in SKIP:
                continue
            e_ = s + pd.Timedelta(days=7)
            wk = ((df.order_purchase_timestamp >= s) & (df.order_purchase_timestamp < e_)).values
            if wk.sum() < MIN_N or y[wk].sum() < MIN_LATE or y[wk].sum() == wk.sum():
                print(f"{sc} {s.date()} 제외: 테스트 {int(wk.sum())}건, 지연 {int(y[wk].sum())}건", flush=True)
                continue
            preds = {}
            for sample in (() if (sc, s.date().isoformat()) in CLF_ONLY else ("censored", "delivered_only", "settled")):
                m = SurvivalDelayModel(dcol, sample=sample, **st).fit(df, XS, s)
                preds[f"aft_{sample}"] = m.predict_late_proba(df, XS[wk])
            use, *_ = survival_targets(df, dcol, s, "settled")
            clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                     random_state=0)
            clf_only = (sc, s.date().isoformat()) in CLF_ONLY
            if not clf_only:  # CLF_ONLY 날짜는 사전 등록 결과에 이미 있으므로 다시 맞추지 않는다
                clf.fit(XL[use], y[use])
                preds["clf_known"] = clf.predict_proba(XL[wk])[:, 1]
            if sc == "B":  # 같은 피처(XS) 비교: AFT 와 피처를 맞춘 확정 표본 분류기 (사전 등록 외)
                clf2 = lgb.LGBMClassifier(**clf.get_params()).fit(XS[use], y[use])
                preds["clf_known_XS"] = clf2.predict_proba(XS[wk])[:, 1]
            het = heterogeneity(df, region, s)
            yt = y[wk]
            if PRED_OUT:
                preds_all.append(pd.DataFrame({"data": f"olist_{sc}", "tau": s.date().isoformat(), "y": yt,
                                               "censored": preds["aft_censored"], "arrived": preds["aft_delivered_only"],
                                               "known": preds["clf_known"]}))
            for k, p in preds.items():
                rows.append(dict(scenario=sc, tau=s.date().isoformat(), model=k, n_test=int(wk.sum()),
                                 late_rate=float(yt.mean()), het_region=het, auc=roc_auc_score(yt, p),
                                 brier=brier_score_loss(yt, np.clip(p, 0, 1)),
                                 pcoc=float(np.mean(p) / yt.mean())))
            print(f"{sc} {s.date()} late={yt.mean():.3f} AUC "
                  + "/".join(f"{r['auc']:.3f}" for r in rows[-len(preds):]) + f" ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUT / out_name, index=False)
            if PRED_OUT:
                pd.concat(preds_all).to_parquet(PRED_OUT, index=False)
    if PRED_OUT:
        pd.concat(preds_all).to_parquet(PRED_OUT, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(*sys.argv[1:2])
