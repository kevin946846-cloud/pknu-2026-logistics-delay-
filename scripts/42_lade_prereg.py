"""세 번째 도메인: LaDe-P(Cainiao 픽업) 마감 초과 예측. 사전 등록 docs/preregistration_lade.md 그대로.

사용: python scripts/42_lade_prereg.py <parquet 폴더> <출력 csv> [L시간 ...]
"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score

COLS = ["order_id", "region_id", "city", "courier_id", "accept_time", "time_window_start", "time_window_end",
        "lng", "lat", "aoi_type", "pickup_time"]
TEST_H = 5  # 변경 기록 12/24 11:58
# 사전 등록 제외 규칙: 테스트 지연·정시가 각각 5건 미만이면 제외. 민감도 분석에서만 LADE_MIN_CLASS=1 로 바꾼다.
MIN_CLASS = int(os.environ.get("LADE_MIN_CLASS", 5))
# 민감도 분석용: 이 CSV(쉼표로 여러 개)에 이미 있는 (도시, 판단 시점)은 건너뛴다(판단 시점마다 독립 학습이므로 결과는 같다).
SKIP = os.environ.get("LADE_SKIP_CSV")


def ts(s):
    return pd.to_datetime("2022-" + s, format="%Y-%m-%d %H:%M:%S")


def load_city(f):
    d = pd.read_parquet(f, columns=COLS)
    a, ws, we, p = (ts(d[c]) for c in ["accept_time", "time_window_start", "time_window_end", "pickup_time"])
    d = d.assign(a=a, ws=ws, d=we, p=p)
    d["e"] = (d.d - d.a).dt.total_seconds() / 3600
    d["T"] = (d.p - d.a).dt.total_seconds() / 3600
    d = d[d.e > 0].sort_values("a").reset_index(drop=True)
    # 기사 부하: 같은 기사가 접수 직전 2시간 동안 받은 건수
    load = np.zeros(len(d))
    for _, idx in d.groupby("courier_id").indices.items():
        t = d.a.values[idx].astype("int64")
        load[idx] = np.arange(len(t)) - np.searchsorted(t, t - 2 * 3600 * 10**9, side="left")
    d["load2h"] = load
    return d


def features(d):
    X = pd.DataFrame(index=d.index)
    X["region"] = pd.Categorical(d.region_id)
    X["aoi_type"] = pd.Categorical(d.aoi_type)
    X["lng"], X["lat"] = d.lng, d.lat
    X["hour"] = d.a.dt.hour + d.a.dt.minute / 60
    X["dow"] = d.a.dt.dayofweek
    X["log_e"] = np.log(d.e)
    X["lead"] = (d.ws - d.a).dt.total_seconds() / 3600
    X["winlen"] = (d.d - d.ws).dt.total_seconds() / 3600
    X["load2h"] = d.load2h
    return X


def fit_aft(X, lo, hi, scale, seed=0):
    m = xgb.DMatrix(X, enable_categorical=True)
    m.set_float_info("label_lower_bound", lo)
    m.set_float_info("label_upper_bound", hi)
    obs = np.isfinite(hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=scale,
                  tree_method="hist", learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, seed=seed, nthread=2, max_cat_to_onehot=1,
                  base_score=float(np.exp(np.median(np.log(lo[obs])))))
    return xgb.train(params, m, num_boost_round=300)


def aft_late(b, X, e, scale):
    mu = b.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    return 1 - norm.cdf((np.log(e) - mu) / scale)


def clf(X, y, Xte, seed=0):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
    m.fit(X, y)
    return m.predict_proba(Xte)[:, 1]


def heterogeneity(d, tau):
    done = d.p <= tau
    cur = d[done & (d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)]
    prev = d[done & (d.a >= tau - pd.Timedelta(days=8)) & (d.a < tau - pd.Timedelta(days=1))]
    a, b = cur.groupby("region_id")["T"].median(), prev.groupby("region_id")["T"].median()
    na, nb = cur.groupby("region_id").size(), prev.groupby("region_id").size()
    ok = (na.reindex(a.index).fillna(0) >= 30) & (nb.reindex(a.index).fillna(0) >= 30)
    r = np.log((a[ok] / b.reindex(a[ok].index)).dropna().clip(1e-3, 1e3))
    return float(r.std()) if len(r) >= 3 else np.nan


def _skip_keys():
    if not hasattr(_skip_keys, "k"):
        k = pd.concat([pd.read_csv(f, usecols=["city", "tau"]) for f in SKIP.split(",")])
        _skip_keys.k = set(zip(k.city, k.tau.astype(str)))
    return _skip_keys.k


def run_city(d, Ls, rows, t0):
    X = features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    city = d.city.iat[0]
    for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
        tau = day + pd.Timedelta(hours=12)
        te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=TEST_H))).to_numpy()
        yte = y[te]
        if SKIP and (city, str(tau)) in _skip_keys():
            continue
        if yte.sum() < MIN_CLASS or (1 - yte).sum() < MIN_CLASS:
            continue
        Xte, ete = X[te], e[te]
        C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
        closed = (d.p <= tau).to_numpy()
        het = heterogeneity(d, tau)
        for L in Ls:
            win = ((d.a >= tau - pd.Timedelta(hours=L)) & (d.a < tau)).to_numpy()
            cb = win & closed
            known = win & (closed | (e <= C))
            scale = float(np.std(np.log(np.clip(T[cb], 1e-3, None))) * 0.5)
            lo = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
            hi = np.where(closed[win], T[win].clip(min=1e-3), np.inf)
            preds = {"censored": aft_late(fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
            Ta = T[cb].clip(min=1e-3)
            preds["arrived"] = aft_late(fit_aft(X[cb], Ta, Ta, scale), Xte, ete, scale)
            preds["known"] = clf(X[known], y[known], Xte)
            base = dict(city=city, tau=str(tau), L=L, n_train=int(win.sum()), n_unres=int((win & ~known).sum()),
                        n_open=int((win & ~closed).sum()), n_test=int(te.sum()), late_rate=float(yte.mean()),
                        het_region=het, scale=scale)
            for k, p in preds.items():
                rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                             "pcoc": float(p.mean() / yte.mean())})
        print(f"{city} {tau} late={yte.mean():.3f} ({time.time()-t0:.0f}s)", flush=True)


def main(src, out, Ls):
    rows, t0 = [], time.time()
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        run_city(load_city(f), Ls, rows, t0)
        pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]] or [24, 72])
