"""LaDe 사전 등록 이후 탐색 분석(사전 등록 아님): censored 학습의 분포 가정을 풀었을 때.

비교(같은 판단 시점·창·피처, L = 24h):
- aft_fit:  XGBoost AFT, 척도를 고정 규칙 대신 학습 창 안에서 고른다
            (창의 마지막 25% 접수 건을 검증용으로 떼어 중도절단 음의 로그우도가 가장 작은 척도, 후보 = 고정 규칙 × {0.25, 0.5, 1, 2, 4},
             분포 normal/logistic 중 함께 선택). 고른 뒤 창 전체로 다시 학습.
- dth:      이산시간 위험 모형(분포 가정 없음). 접수 후 30분 구간마다 '그 구간에 픽업' 여부를 LightGBM 으로 학습,
            미완료 건은 C 까지의 구간만 들어간다. P(T > e) = Π(1 − h_k), 마지막 구간은 비율만큼.
- known:    사전 등록과 같은 확정 건 LightGBM(기준선).
- hybrid:   known 의 순위는 그대로 두고 logit 을 한 상수만큼 옮겨, 테스트 평균 예측이 dth 의 평균 예측과 같아지게 한 것
            (순위는 확정 건 분류기, 수준은 중도절단 생존모형). 결과 라벨은 쓰지 않는다.
MODE=fast 면 aft_fit 을 건너뛴다.
"""
from __future__ import annotations

import os

import glob
import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import logistic, norm
from sklearn.metrics import brier_score_loss, roc_auc_score

spec = importlib.util.spec_from_file_location("lade", str(Path(__file__).with_name("42_lade_prereg.py")))
lade = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lade)

BIN = 0.5      # 시간
MAXB = 24      # 12시간 이후는 마지막 구간 하나로


def aft_params(scale, dist, base):
    return dict(objective="survival:aft", aft_loss_distribution=dist, aft_loss_distribution_scale=scale,
                tree_method="hist", learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
                colsample_bytree=0.8, seed=0, nthread=2, max_cat_to_onehot=1, base_score=base)


def dm(X, lo, hi):
    m = xgb.DMatrix(X, enable_categorical=True)
    m.set_float_info("label_lower_bound", lo)
    m.set_float_info("label_upper_bound", hi)
    return m


def cens_nll(mu, lo, hi, scale, dist):
    F = norm if dist == "normal" else logistic
    zl = (np.log(lo) - mu) / scale
    obs = np.isfinite(hi)
    ll = np.where(obs, F.logpdf(zl) - np.log(scale) - np.log(lo), F.logsf(zl))
    return -float(np.mean(ll))


def fit_aft_select(X, lo, hi, a, scale0):
    obs = np.isfinite(hi)
    base = float(np.exp(np.median(np.log(lo[obs]))))
    cut = np.quantile(a, 0.75)
    tr, va = a < cut, a >= cut
    best = None
    for dist in ["normal", "logistic"]:
        for k in [0.25, 0.5, 1, 2, 4]:
            s = scale0 * k
            b = xgb.train(aft_params(s, dist, base), dm(X[tr], lo[tr], hi[tr]), num_boost_round=300)
            mu = b.predict(xgb.DMatrix(X[va], enable_categorical=True), output_margin=True)
            v = cens_nll(mu, lo[va], hi[va], s, dist)
            if best is None or v < best[0]:
                best = (v, s, dist)
    _, s, dist = best
    b = xgb.train(aft_params(s, dist, base), dm(X, lo, hi), num_boost_round=300)
    return b, s, dist


def aft_late(b, X, e, s, dist):
    F = norm if dist == "normal" else logistic
    mu = b.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    return F.sf((np.log(e) - mu) / s)


def person_period(X, dur, event):
    nb = np.minimum(np.ceil(np.maximum(dur, 1e-6) / BIN).astype(int), MAXB)
    rep = np.repeat(np.arange(len(dur)), nb)
    k = np.concatenate([np.arange(n) for n in nb])
    y = np.zeros(len(rep), dtype=int)
    last = np.cumsum(nb) - 1
    y[last] = event.astype(int)
    P = X.iloc[rep].reset_index(drop=True)
    P["k"] = k
    return P, y


def dth_late(X, dur, event, Xte, ete):
    P, y = person_period(X, dur, event)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    m.fit(P, y)
    n = len(Xte)
    logS = np.zeros(n)
    full = np.floor(ete / BIN).astype(int)
    frac = ete / BIN - full
    for k in range(MAXB):
        Q = Xte.reset_index(drop=True).copy()
        Q["k"] = k
        h = np.clip(m.predict_proba(Q)[:, 1], 1e-6, 1 - 1e-6)
        w = np.where(k < full, 1.0, np.where(k == full, frac, 0.0))
        if k == MAXB - 1:  # 마지막 구간은 상수 위험으로 남은 구간 수만큼
            w = np.where(full >= MAXB - 1, (ete / BIN) - (MAXB - 1), w)
        logS += w * np.log1p(-h)
    return np.exp(logS)


def level_shift(p, target):
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    lo_, hi_ = -30.0, 30.0
    for _ in range(80):
        m = (lo_ + hi_) / 2
        if (1 / (1 + np.exp(-(z + m)))).mean() < target:
            lo_ = m
        else:
            hi_ = m
    return 1 / (1 + np.exp(-(z + (lo_ + hi_) / 2)))


def run_city(d, rows, t0, L=24):
    X = lade.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    a = d.a.values.astype("int64") / 3.6e12
    y = (T > e).astype(int)
    city = d.city.iat[0]
    for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
        tau = day + pd.Timedelta(hours=12)
        te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
        yte = y[te]
        if yte.sum() < 5 or (1 - yte).sum() < 5:
            continue
        Xte, ete = X[te], e[te]
        C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
        closed = (d.p <= tau).to_numpy()
        win = ((d.a >= tau - pd.Timedelta(hours=L)) & (d.a < tau)).to_numpy()
        cb = win & closed
        known = win & (closed | (e <= C))
        scale0 = float(np.std(np.log(np.clip(T[cb], 1e-3, None))) * 0.5)
        lo = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
        hi = np.where(closed[win], T[win].clip(min=1e-3), np.inf)
        preds, s, dist = {}, scale0, "normal"
        if os.environ.get("MODE") != "fast":
            b, s, dist = fit_aft_select(X[win], lo, hi, a[win], scale0)
            preds["aft_fit"] = aft_late(b, Xte, ete, s, dist)
        dur = np.where(closed[win], T[win], C[win])
        preds["dth"] = dth_late(X[win], dur, closed[win], Xte, ete)
        preds["known"] = lade.clf(X[known], y[known], Xte)
        preds["hybrid"] = level_shift(preds["known"], preds["dth"].mean())
        base = dict(city=city, tau=str(tau), L=L, n_test=int(te.sum()), late_rate=float(yte.mean()),
                    scale0=scale0, scale_sel=s, dist_sel=dist)
        for k, p in preds.items():
            rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                         "pcoc": float(p.mean() / yte.mean())})
        print(f"{city} {tau} s={s/scale0:.2f}x {dist} ({time.time()-t0:.0f}s)", flush=True)


def main(src, out):
    rows, t0 = [], time.time()
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        run_city(lade.load_city(f), rows, t0)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
