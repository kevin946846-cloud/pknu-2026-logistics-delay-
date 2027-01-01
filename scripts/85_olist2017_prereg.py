"""E9 확증 검증: Olist 2017 (docs/preregistration_E9_olist2017.md). 등록 뒤 이 파일 그대로 실행한다.

E7(scripts/81, Philly311)과 같은 프로토콜을 배송 도메인에 적용한다. 다른 점은 데이터 적재와 피처뿐이다.

데이터: data/external/olist (Kaggle Olist 공개 자료, 해시는 docs/data_manifest.md). 2017-01-01 ~ 2018-01-01 구매, 배송 완료 주문
        (src.external.build_competition_format 과 같은 대상 기준).
시각 원점: 결제 승인 시각(order_approved_at, 대회 시나리오 A 의 판단 열).
기한: 예정일(order_estimated_delivery_date) 다음 날 0시. e = 기한 − 승인(일), T = 수령 − 승인(일). 지연 = 수령 날짜 > 예정일(src.data.add_label).
피처: 대회 시나리오 A 의 접수 시점 피처(src.features.feature_lists('A', realtime=False), 드리프트 피처 2개 제외, scripts/41 과 같음).
      영업일 계산의 공휴일 목록에 2017년 브라질 연방 공휴일을 더한다(대회 코드는 2018년만 담고 있음).
판단 시점: 2017-04-03 ~ 2017-12-25 매주 월요일 0시, 학습 창 = 승인 시각이 판단 시점 직전 90일인 주문, 테스트 = 판단 시점부터 7일 동안 구매한 주문.
          테스트 지연·정시가 각 5건 미만이면 그 판단 시점은 제외.
모형: censored·arrived AFT(scripts/40 규칙, 척도 = 학습 창 완료 건 log T 표준편차 × 0.5), known(K)·mature 분류기(scripts/40 clf),
      기한 상대 위험 모형(scripts/57 fit_dth, 1일 구간, 90구간).

사용: python scripts/85_olist2017_prereg.py            → outputs/olist2017_prereg.csv, outputs/pred_olist2017.parquet
      DRY_RUN=1 python scripts/85_olist2017_prereg.py  → 첫 판단 시점에서 다섯 모형을 맞추고 예측이 모두 유한한지만 확인
                                                         (라벨·성능은 계산하지 않고 파일도 저장하지 않음)
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

# 2017년 브라질 연방 공휴일·임시 휴무일(카니발, 재의 수요일 포함). 2018년 목록은 대회 코드 그대로.
config.BR_HOLIDAYS_2018 = ["2017-01-01", "2017-02-27", "2017-02-28", "2017-03-01", "2017-04-14", "2017-04-21",
                           "2017-05-01", "2017-06-15", "2017-09-07", "2017-10-12", "2017-11-02", "2017-11-15",
                           "2017-12-25"] + list(config.BR_HOLIDAYS_2018)
from src.data import add_label  # noqa: E402
from src.external import build_competition_format, load_tables  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402

OUT = ROOT / "outputs"
W_DAYS, TEST_DAYS, MIN_CLASS = 90, 7, 5
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
DRY = os.environ.get("DRY_RUN") == "1"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b40", "40_boston311.py")
h = _load("h57", "57_deadline_hazard_all.py")


def load():
    df = build_competition_format(load_tables(), start="2017-01-01", end="2018-01-01")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    t0 = df.order_approved_at
    df["e"] = ((df.order_estimated_delivery_date + pd.Timedelta(days=1) - t0).dt.total_seconds() / 86400)
    df["T"] = (df.order_delivered_customer_date - t0).dt.total_seconds() / 86400
    df = df[(df.e > 1 / 24) & (df["T"] >= 0)].reset_index(drop=True)
    return df


def features(df):
    feats = build_features(df, "A", realtime=True)
    num, cat = feature_lists("A", realtime=False, drop=DRIFT)
    return feats[num + cat].reset_index(drop=True)


def main():
    df = load()
    X = features(df)
    T, e, y = df["T"].to_numpy(), df.e.to_numpy(), df.is_late.to_numpy()
    ap, pu = df.order_approved_at, df.order_purchase_timestamp
    rows, preds_all, t0 = [], [], time.time()
    for tau in pd.date_range("2017-04-03", "2017-12-25", freq="W-MON"):
        win = ((ap >= tau - pd.Timedelta(days=W_DAYS)) & (ap < tau)).to_numpy()
        te = ((pu >= tau) & (pu < tau + pd.Timedelta(days=TEST_DAYS))).to_numpy()
        C = (tau - ap).dt.total_seconds().to_numpy() / 86400
        closed_before = win & (T <= C)
        known = win & (closed_before | (e <= C))
        mature = win & (e <= C)
        Xte, ete = X[te], e[te]
        if not DRY:
            yte = y[te]
            if yte.sum() < MIN_CLASS or (1 - yte).sum() < MIN_CLASS or win.sum() == 0:
                print(f"{tau.date()} 제외", flush=True)
                continue
        lo = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        hi = np.where(closed_before[win], np.clip(T[win], 1e-3, None), np.inf)
        scale = float(np.std(np.log(np.clip(T[closed_before], 1e-3, None))) * 0.5)
        preds = {"censored": b.aft_late(b.fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
        Ta = T[closed_before].clip(min=1e-3)
        preds["arrived"] = b.aft_late(b.fit_aft(X[closed_before], Ta, Ta, scale), Xte, ete, scale)
        lab = np.where(closed_before, T > e, True)
        preds["known"] = b.clf(X[known], lab[known].astype(int), Xte)
        preds["mature"] = b.clf(X[mature], lab[mature].astype(int), Xte)
        m, _ = h.fit_dth(X[win].reset_index(drop=True), lo, closed_before[win], e[win], 1.0, W_DAYS)
        preds["dth_dl"] = h.late_prob(m, Xte, ete, 1.0, W_DAYS)
        if DRY:
            fin = {k: bool(np.all(np.isfinite(v))) for k, v in preds.items()}
            print(f"DRY {tau.date()}: orders {len(df):,}, features {X.shape[1]}, window {int(win.sum()):,}, "
                  f"closed {int(closed_before.sum()):,}, known {int(known.sum()):,}, mature {int(mature.sum()):,}, "
                  f"test {int(te.sum()):,}, scale {scale:.3f}, all finite {fin} ({time.time()-t0:.0f}s)")
            return
        h.record(rows, dict(tau=tau.date().isoformat(), n_train=int(win.sum()), n_test=int(te.sum()),
                            late_rate=float(yte.mean()), scale=scale), preds, yte)
        preds_all.append(pd.DataFrame({"data": "olist2017", "tau": tau.date().isoformat(), "y": yte, "e": ete, **preds}))
        pd.DataFrame(rows).to_csv(OUT / "olist2017_prereg.csv", index=False)
        pd.concat(preds_all).to_parquet(OUT / "pred_olist2017.parquet", index=False)
        print(f"{tau.date()} done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
