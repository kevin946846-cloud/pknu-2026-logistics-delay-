"""기한 상대 이산시간 위험 모형을 Boston 311, Olist(시나리오 A), Meituan 으로 확장 (사전 등록 외, 탐색).

5.5절에서 LaDe 에만 적용한 모형(46번 dth_dl)을 나머지 세 데이터에 같은 방식으로 적용한다.
판단 시점, 학습 창, 테스트 집합, 피처, 확정 표본 분류기(known)는 각 데이터의 사전 등록 스크립트(40, 41, 49)와 같다.

dth_dl: 학습 창의 모든 건을 구간(Boston·Olist 1일, Meituan 5분)마다 한 행으로 펼치고, 그 구간에 완료되면 1,
        아니면 0 인 이산시간 위험을 LightGBM 으로 학습한다. 피처는 원래 피처 + 구간 번호 k + '구간 시작 시점의
        기한까지 남은 시간(e − k·Δ)'. 진행 중 건은 판단 시점까지의 구간만 들어가므로 중도절단으로 쓰인다.
        지연 확률 = S(e | x) = Π_k (1 − h_k), 마지막 구간 뒤로는 마지막 위험이 이어진다고 둔다.
known : 각 데이터의 사전 등록 확정 표본 LightGBM 을 같은 시드로 다시 맞춘다(사전 등록 결과와 같은 값).

사용: python scripts/57_deadline_hazard_all.py {boston|meituan|olist} [출력 CSV] [건별 예측 parquet]
출력: outputs/deadline_hazard_<data>.csv (판단 시점 × 모형의 AUC, Brier, PCOC), 선택적으로 건별 예측.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
# DTH_ONLY=1: 확정 표본 분류기(known)는 사전 등록 결과와 같은 값이므로 다시 맞추지 않는다(요약은 사전 등록 CSV 의 known 을 쓴다).
DTH_ONLY = os.environ.get("DTH_ONLY") == "1"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def lgbm(seed=0):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed, n_jobs=1)


def fit_dth(X, dur, event, e, BIN, MAXB):
    nb = np.minimum(np.ceil(np.maximum(dur, 1e-6) / BIN).astype(int), MAXB)
    rep = np.repeat(np.arange(len(dur)), nb)
    k = np.concatenate([np.arange(n) for n in nb])
    y = np.zeros(len(rep), dtype=int)
    last = np.cumsum(nb) - 1
    y[last] = (event & (dur <= MAXB * BIN)).astype(int)
    P = X.iloc[rep].reset_index(drop=True)
    P["k"] = k
    P["to_deadline"] = e[rep] - k * BIN
    m = lgbm()
    m.fit(P, y)
    return m, int(len(rep))


def late_prob(m, X, e, BIN, MAXB):
    """S(e | x): 구간별 상수 위험, 마지막 구간 뒤로는 그 위험이 이어진다."""
    full = np.floor(e / BIN).astype(int)
    frac = e / BIN - full
    base = X.reset_index(drop=True)
    logS = np.zeros(len(X))
    kmax = min(int(full.max()) + 1, MAXB)
    for k in range(kmax):
        Q = base.copy()
        Q["k"] = k
        Q["to_deadline"] = e - k * BIN
        h = np.clip(m.predict_proba(Q)[:, 1], 1e-6, 1 - 1e-6)
        w = np.where(k < full, 1.0, np.where(k == full, frac, 0.0))
        if k == MAXB - 1:
            w = np.where(full >= MAXB - 1, e / BIN - (MAXB - 1), w)
        logS += w * np.log1p(-h)
    return np.exp(logS)


def record(rows, base, preds, yte):
    for k, p in preds.items():
        rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, np.clip(p, 0, 1)),
                     "pcoc": float(np.mean(p) / max(yte.mean(), 1e-6))})


class Saver:
    def __init__(self, out, pred_out):
        self.out, self.pred_out = Path(out), pred_out
        self.rows = pd.read_csv(self.out).to_dict("records") if self.out.exists() else []
        self.done = {str(r["tau"]) for r in self.rows}
        self.preds = [pd.read_parquet(pred_out)] if pred_out and Path(pred_out).exists() else []

    def save(self, tau, base, preds, yte, data, extra=None):
        record(self.rows, base, preds, yte)
        pd.DataFrame(self.rows).to_csv(self.out, index=False)
        if self.pred_out:
            self.preds.append(pd.DataFrame({"data": data, "tau": str(tau), "y": yte, **(extra or {}), **preds}))
            pd.concat(self.preds).to_parquet(self.pred_out, index=False)


def run_boston(sv, t0):
    b = _load("b40", "40_boston311.py")
    d = b.load()
    X = b.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    Cend = (b.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS"):
        if tau.date().isoformat() in sv.done:
            continue
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=b.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        closed_before = win & np.isfinite(T) & (T <= C)
        known = win & (closed_before | (e <= C))
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete, yte = X[te][ok], e[te][ok], yte[ok].astype(int)
        yk = np.where(closed_before, (T > e), True)[known].astype(int)
        preds = {} if DTH_ONLY else {"known": b.clf(X[known], yk, Xte)}
        dur = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        m, n_pp = fit_dth(X[win], dur, closed_before[win], e[win], 1.0, 60)
        preds["dth_dl"] = late_prob(m, Xte, ete, 1.0, 60)
        sv.save(tau.date().isoformat(), dict(tau=tau.date().isoformat(), n_test=len(yte), late_rate=float(yte.mean()),
                                            n_person_period=n_pp), preds, yte, "boston")
        print(f"boston {tau.date()} AUC dth={sv.rows[-1]['auc']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)


def run_meituan(sv, t0):
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d)
    # 2시간 학습 창 안에서 시각(hour)은 달력 시각과 같아 양성성 위반(6.1절)을 일으킨다: 최근 접수 건은 이른 구간만
    # 관측되므로 hour 가 큰 잎에는 이른 구간 행만 남아 위험이 낮게 학습된다. 위험 모형에서만 hour 를 뺀다.
    Xh = X.drop(columns=["hour"])
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for h in range(10, 22):
            tau = day + pd.Timedelta(hours=h)
            if str(tau) in sv.done:
                continue
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
            yte = y[te]
            if yte.sum() < mt.MIN_CLASS or (1 - yte).sum() < mt.MIN_CLASS:
                continue
            Xte, ete = X[te], e[te]
            C = (tau - d.a).dt.total_seconds().to_numpy() / 60
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
            known = win & (closed | (e <= C))
            preds = {} if DTH_ONLY else {"known": mt.clf(X[known], y[known], Xte)}
            dur = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
            m, n_pp = fit_dth(Xh[win], dur, closed[win], e[win], 5.0, 36)
            preds["dth_dl"] = late_prob(m, Xh[te], ete, 5.0, 36)
            sv.save(str(tau), dict(tau=str(tau), n_test=int(te.sum()), late_rate=float(yte.mean()),
                                   n_person_period=n_pp), preds, yte, "meituan", {"e": ete})
            print(f"meituan {tau} AUC dth={sv.rows[-1]['auc']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)


def run_olist(sv, t0):
    sys.path.insert(0, str(ROOT))
    from src import config
    from src.data import add_label
    from src.external import build_competition_format, load_tables
    from src.features import build_features, feature_lists
    from src.survival import late_threshold_days, survival_targets
    o41 = _load("o41", "41_olist_future_prereg.py")
    df = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    y = df.is_late.values
    sc = "A"
    feats = build_features(df, sc, realtime=True)
    XS = feats[sum(feature_lists(sc, realtime=False, drop=o41.DRIFT), [])]
    XL = feats[sum(feature_lists(sc, realtime=False, drop=o41.DRIFT), [])]
    dcol = config.DECISION_COL[sc]
    e_all = late_threshold_days(df, dcol)
    for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"):
        if s.date().isoformat() in sv.done:
            continue
        wk = ((df.order_purchase_timestamp >= s) & (df.order_purchase_timestamp < s + pd.Timedelta(days=7))).values
        if wk.sum() < o41.MIN_N or y[wk].sum() < o41.MIN_LATE or y[wk].sum() == wk.sum():
            continue
        use_k, *_ = survival_targets(df, dcol, s, "settled")
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        clf.fit(XL[use_k], y[use_k])
        preds = {"known": clf.predict_proba(XL[wk])[:, 1]}
        use, lower, upper, done = survival_targets(df, dcol, s, "censored")
        m, n_pp = fit_dth(XS[use], lower[use], done[use], e_all[use], 1.0, 60)
        preds["dth_dl"] = late_prob(m, XS[wk], e_all[wk], 1.0, 60)
        yt = y[wk]
        sv.save(s.date().isoformat(), dict(tau=s.date().isoformat(), n_test=int(wk.sum()), late_rate=float(yt.mean()),
                                          n_person_period=n_pp), preds, yt, "olist_A")
        print(f"olist {s.date()} AUC dth={sv.rows[-1]['auc']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    data = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else str(OUT / f"deadline_hazard_{data}.csv")
    pred_out = sys.argv[3] if len(sys.argv) > 3 else None
    {"boston": run_boston, "meituan": run_meituan, "olist": run_olist}[data](Saver(out, pred_out), time.time())
