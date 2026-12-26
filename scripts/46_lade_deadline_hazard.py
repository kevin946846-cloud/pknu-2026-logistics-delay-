"""LaDe 순위 격차 보완 탐색(사전 등록 외): 확정 건 분류기의 순위를 중도절단 정보로 넘을 수 있는가.

같은 판단 시점(이틀 간격 12:00), 학습 창 24h, 테스트 5h, 같은 피처.
- known:    확정 건 LightGBM (기준선, 42·43번과 같음)
- dth:      이산시간 위험(30분 구간, 경과 시간 축) — 43번과 같음
- dth_dl:   이산시간 위험에 '구간 시작 시점의 기한까지 남은 시간(e − k·Δ)'과 '창 시작까지 남은 시간'을 피처로 추가
            (위험이 경과 시간이 아니라 기한·픽업 창과의 상대 위치에 따라 달라지는 구조를 직접 학습)
- distill:  확정 건은 실제 라벨, 미확정(아직 픽업 전이고 기한도 안 지난) 건은 dth_dl 의 조건부 지연 확률
            1 − S(e)/S(C) 를 소프트 라벨로 써서 LightGBM 분류기를 학습(라벨 1·0 두 행에 가중치 p, 1 − p)
"""
from __future__ import annotations

import glob
import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lx", str(HERE / "43_lade_explore.py"))
lx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lx)
lade = lx.lade
BIN, MAXB = lx.BIN, lx.MAXB


def lgbm(seed=0):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)


def add_rel(P, e, lead):
    P = P.copy()
    P["to_deadline"] = e - P["k"].to_numpy() * BIN
    P["to_winstart"] = lead - P["k"].to_numpy() * BIN
    return P


def fit_dth(X, dur, event, e, lead, rel):
    nb = np.minimum(np.ceil(np.maximum(dur, 1e-6) / BIN).astype(int), MAXB)
    rep = np.repeat(np.arange(len(dur)), nb)
    k = np.concatenate([np.arange(n) for n in nb])
    y = np.zeros(len(rep), dtype=int)
    y[np.cumsum(nb) - 1] = event.astype(int)
    P = X.iloc[rep].reset_index(drop=True)
    P["k"] = k
    if rel:
        P = add_rel(P, e[rep], lead[rep])
    m = lgbm()
    m.fit(P, y)
    return m


def log_surv(m, X, t, e, lead, rel):
    """log S(t | x) for each row, t in hours (piecewise-constant hazard per 30-min bin)."""
    n = len(X)
    out = np.zeros(n)
    full = np.floor(t / BIN).astype(int)
    frac = t / BIN - full
    base = X.reset_index(drop=True)
    for k in range(MAXB):
        if not ((full >= k).any()):
            break
        Q = base.copy()
        Q["k"] = k
        if rel:
            Q = add_rel(Q, e, lead)
        h = np.clip(m.predict_proba(Q)[:, 1], 1e-6, 1 - 1e-6)
        w = np.where(k < full, 1.0, np.where(k == full, frac, 0.0))
        if k == MAXB - 1:
            w = np.where(full >= MAXB - 1, t / BIN - (MAXB - 1), w)
        out += w * np.log1p(-h)
    return out


def run_city(d, rows, t0):
    X = lade.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    lead = X["lead"].to_numpy()
    y = (T > e).astype(int)
    city = d.city.iat[0]
    for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
        tau = day + pd.Timedelta(hours=12)
        te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
        yte = y[te]
        if yte.sum() < 5 or (1 - yte).sum() < 5:
            continue
        Xte, ete, lte = X[te], e[te], lead[te]
        C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
        closed = (d.p <= tau).to_numpy()
        win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
        known = win & (closed | (e <= C))
        dur = np.where(closed[win], T[win], C[win])
        P = {"known": lade.clf(X[known], y[known], Xte)}
        m0 = fit_dth(X[win], dur, closed[win], e[win], lead[win], rel=False)
        P["dth"] = np.exp(log_surv(m0, Xte, ete, ete, lte, rel=False))
        m1 = fit_dth(X[win], dur, closed[win], e[win], lead[win], rel=True)
        P["dth_dl"] = np.exp(log_surv(m1, Xte, ete, ete, lte, rel=True))
        # 증류: 미확정 건의 조건부 지연 확률
        und = win & ~known
        Xu, eu, Cu, lu = X[und], e[und], C[und], lead[und]
        pu = 1 - np.exp(log_surv(m1, Xu, eu, eu, lu, rel=True) - log_surv(m1, Xu, np.minimum(Cu, eu), eu, lu, rel=True))
        pu = np.clip(pu, 0, 1)
        Xk, yk = X[known], y[known]
        Xd = pd.concat([Xk, Xu, Xu], ignore_index=True)
        yd = np.concatenate([yk, np.ones(len(Xu), int), np.zeros(len(Xu), int)])
        wd = np.concatenate([np.ones(len(Xk)), pu, 1 - pu])
        md = lgbm()
        md.fit(Xd, yd, sample_weight=wd)
        P["distill"] = md.predict_proba(Xte)[:, 1]
        base = dict(city=city, tau=str(tau), n_test=int(te.sum()), late_rate=float(yte.mean()), n_und=int(und.sum()))
        for k, p in P.items():
            rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                         "pcoc": float(p.mean() / yte.mean())})
        print(f"{city} {tau} ({time.time()-t0:.0f}s)", flush=True)


def main(src, out):
    rows, t0 = [], time.time()
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        run_city(lade.load_city(f), rows, t0)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
