"""E7 확증 검증: Philly311 2022~2025 (docs/preregistration_E7_philly.md). 등록 뒤 이 파일 그대로 실행한다.

Boston 311 프로토콜(scripts/40·63)과 같고, 다른 점은 데이터 열 이름, 주간 판단 시점, 기한 상대 위험 모형의 구간 수(학습 창 90일 = 90구간),
그리고 기한 경과 건만 쓴 분류기(mature)를 비교 모형에 더한 것뿐이다.

데이터: data/external/philly311/public_cases_fc*.csv (해시는 docs/data_manifest.md)
대상: service_type 이 'Information Request' 가 아니고 expected_datetime 이 있는 건.
기한: expected_datetime 은 날짜만 담긴 값(UTC 0시)이므로, 그 날짜가 끝나는 미국 동부 시각(다음 날 0시, America/New_York)을 기한으로 둔다.
e = 기한 − 접수(일), T = 종료 − 접수(일, 음수면 결측). e ≤ 1시간 제외.
관측 끝 END = 2026-12-23 00:00 UTC (자료의 종료·갱신 시각 최대값의 날짜). 테스트 라벨: 종료 건은 T > e, 미종료 건은 END 에 기한이 지났으면 지연, 아니면 제외.
판단 시점: 2022-04-04 ~ 2025-12-22 매주 월요일 0시(UTC), 학습 창 90일, 테스트 = 판단 시점부터 7일 접수 건. 테스트 지연·정시가 각 5건 미만이면 제외.
모형: censored·arrived AFT(scripts/40 규칙), known(K)·mature 분류기(scripts/40 clf), 기한 상대 위험 모형(scripts/57 fit_dth, 1일 구간, 90구간).

사용: python scripts/81_philly_prereg.py            → outputs/philly_prereg.csv, outputs/pred_philly.parquet
      DRY_RUN=1 python scripts/81_philly_prereg.py  → 첫 판단 시점만 돌려 크기만 출력(성능·라벨 통계 출력 없음, 파일 저장 없음)
"""
import glob
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
SRC = ROOT / "data/external/philly311"
END = pd.Timestamp("2026-12-23", tz="UTC")
W_DAYS, TEST_DAYS, MIN_CLASS, TOPK = 90, 7, 5, 150
CATS = ["service_name", "service_code", "agency_responsible", "service_type", "zipcode"]
DRY = os.environ.get("DRY_RUN") == "1"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b40", "40_boston311.py")
h = _load("h57", "57_deadline_hazard_all.py")


def load():
    cols = ["service_request_id", "requested_datetime", "expected_datetime", "closed_datetime"] + CATS
    d = pd.concat([pd.read_csv(f, usecols=cols, dtype=str) for f in sorted(glob.glob(str(SRC / "public_cases_fc*.csv")))],
                  ignore_index=True).drop_duplicates("service_request_id")
    d = d[d.service_type != "Information Request"]
    for c in ["requested_datetime", "expected_datetime", "closed_datetime"]:
        d[c] = pd.to_datetime(d[c], errors="coerce", utc=True)
    d = d[d.requested_datetime.notna() & d.expected_datetime.notna()]
    deadline = (pd.to_datetime(d.expected_datetime.dt.date) + pd.Timedelta(days=1)).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    d["e"] = (deadline - d.requested_datetime).dt.total_seconds() / 86400
    d = d[d.e > 1 / 24]
    d["T"] = (d.closed_datetime - d.requested_datetime).dt.total_seconds() / 86400
    d.loc[d["T"] < 0, "T"] = np.nan
    return d.sort_values("requested_datetime").reset_index(drop=True)


def features(d):
    X = pd.DataFrame(index=d.index)
    for c in CATS:
        top = d[c].value_counts().index[:TOPK]
        X[c] = pd.Categorical(np.where(d[c].isin(top), d[c], "기타"))
    loc = d.requested_datetime.dt.tz_convert("America/New_York")
    X["hour"] = loc.dt.hour
    X["dow"] = loc.dt.dayofweek
    X["log_e"] = np.log(d.e)
    return X


def main():
    d = load()
    X = features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    rq = d.requested_datetime
    Cend = (END - rq).dt.total_seconds().to_numpy() / 86400
    rows, preds_all, t0 = [], [], time.time()
    for tau in pd.date_range("2022-04-04", "2025-12-22", freq="W-MON", tz="UTC"):
        win = ((rq >= tau - pd.Timedelta(days=W_DAYS)) & (rq < tau)).to_numpy()
        te = ((rq >= tau) & (rq < tau + pd.Timedelta(days=TEST_DAYS))).to_numpy()
        C = (tau - rq).dt.total_seconds().to_numpy() / 86400
        closed_before = win & np.isfinite(T) & (T <= C)
        known = win & (closed_before | (e <= C))
        mature = win & (e <= C)
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete, yte = X[te][ok], e[te][ok], yte[ok].astype(int)
        if not DRY and (yte.sum() < MIN_CLASS or (1 - yte).sum() < MIN_CLASS or win.sum() == 0):
            print(f"{tau.date()} 제외", flush=True)
            continue
        lo = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        # 등록 뒤 수정(결과 전, docs/registration_E7_record.md): 접수와 동시에 종료된 건(T = 0)은 하한만 1e-3 으로 잘려 하한 > 상한이 되어
        # 중도절단 AFT 예측이 모두 NaN 이 되므로, 상한도 같은 값으로 자른다. 다른 모형·규칙은 바꾸지 않는다.
        hi = np.where(closed_before[win], np.clip(T[win], 1e-3, None), np.inf)
        scale = float(np.std(np.log(np.clip(T[closed_before], 1e-3, None))) * 0.5)
        preds = {"censored": b.aft_late(b.fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
        Ta = T[closed_before].clip(min=1e-3)
        preds["arrived"] = b.aft_late(b.fit_aft(X[closed_before], Ta, Ta, scale), Xte, ete, scale)
        lab = np.where(closed_before, (T > e), True)
        preds["known"] = b.clf(X[known], lab[known].astype(int), Xte)
        preds["mature"] = b.clf(X[mature], lab[mature].astype(int), Xte)
        m, _ = h.fit_dth(X[win], lo, closed_before[win], e[win], 1.0, W_DAYS)
        preds["dth_dl"] = h.late_prob(m, Xte, ete, 1.0, W_DAYS)
        if DRY:
            print(f"DRY {tau.date()}: cases {len(d):,}, window {int(win.sum()):,}, known {int(known.sum()):,}, "
                  f"mature {int(mature.sum()):,}, test {len(yte):,}, models {list(preds)} ({time.time()-t0:.0f}s)")
            return
        h.record(rows, dict(tau=tau.date().isoformat(), n_train=int(win.sum()), n_test=len(yte),
                            late_rate=float(yte.mean()), scale=scale), preds, yte)
        preds_all.append(pd.DataFrame({"data": "philly", "tau": tau.date().isoformat(), "y": yte, "e": ete, **preds}))
        pd.DataFrame(rows).to_csv(OUT / "philly_prereg.csv", index=False)
        pd.concat(preds_all).to_parquet(OUT / "pred_philly.parquet", index=False)
        print(f"{tau.date()} done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
