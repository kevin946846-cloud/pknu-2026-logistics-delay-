"""두 번째 도메인: Boston 311 민원 처리 기한 초과 예측 (사전 등록 docs/preregistration_rq1.md 그대로).

라벨 Y = 1{완료 − 접수 > 기한 − 접수}. 데이터 끝(2022-12-31 이후 수집 시점은 알 수 없으므로 2023-01-01 0시)까지 미완료면 중도절단.
판단 시점 2018-07-01 ~ 2022-12-01 매월 1일, 학습 창 90일, 테스트 = 판단 시점 이후 7일 접수 건.
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, brier_score_loss

SRC = Path(os.environ.get("BOSTON311_DIR", Path(__file__).resolve().parents[1] / "data/external/boston311"))
OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "boston311_clean.pkl"
END = pd.Timestamp("2023-01-01")
CATS = ["type", "reason", "subject", "department", "queue", "source", "neighborhood"]
TOPK = 150
W_DAYS, TEST_DAYS = 90, 7
SCALE = 1.0  # AFT 척도: 학습 창의 도착 건 log 소요시간 잔차로 다시 정함(아래)


def load(force=False):
    if CACHE.exists() and not force:
        return pd.read_pickle(CACHE)
    cols = ["case_enquiry_id", "open_dt", "sla_target_dt", "closed_dt", "on_time", "case_status"] + CATS
    parts = []
    for f in sorted(glob.glob(str(SRC / "*.csv"))):
        d = pd.read_csv(f, usecols=cols, low_memory=False)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).drop_duplicates("case_enquiry_id")
    for c in ["open_dt", "sla_target_dt", "closed_dt"]:
        d[c] = pd.to_datetime(d[c], errors="coerce", format="mixed")
    d = d[d.open_dt.notna() & d.sla_target_dt.notna()]
    d = d[(d.open_dt >= "2018-01-01") & (d.open_dt < "2023-01-01")]
    d["e"] = (d.sla_target_dt - d.open_dt).dt.total_seconds() / 86400
    d = d[d.e > 1 / 24]  # 기한이 접수 1시간 이내인 건 제외(즉시 처리형)
    d["T"] = (d.closed_dt - d.open_dt).dt.total_seconds() / 86400
    d.loc[d["T"] < 0, "T"] = np.nan
    d["t"] = (d.open_dt - pd.Timestamp("2018-01-01")).dt.total_seconds() / 86400
    d = d.sort_values("open_dt").reset_index(drop=True)
    d.to_pickle(CACHE)
    return d


def features(d):
    X = pd.DataFrame(index=d.index)
    for c in CATS:
        top = d[c].value_counts().index[:TOPK]
        X[c] = pd.Categorical(np.where(d[c].isin(top), d[c], "기타"))
    X["hour"] = d.open_dt.dt.hour
    X["dow"] = d.open_dt.dt.dayofweek
    X["log_e"] = np.log(d.e)
    return X


def fit_aft(Xtr, lo, hi, scale, seed=0):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    obs = np.isfinite(hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=scale,
                  tree_method="hist", learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, seed=seed, nthread=2, max_cat_to_onehot=1,
                  base_score=float(np.exp(np.median(np.log(lo[obs])))))
    return xgb.train(params, dtr, num_boost_round=300)


def aft_late(b, X, e, scale):
    mu = b.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    return 1 - norm.cdf((np.log(e) - mu) / scale)


def clf(Xtr, ytr, Xte, seed=0):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def heterogeneity(d, tau, group="department"):
    """직전 30일 대비 그룹별 중앙 소요시간 비율의 그룹 간 표준편차(판단 시점까지 완료된 건만 → 사전 등록 정의)."""
    cur = d[(d.open_dt >= tau - pd.Timedelta(days=30)) & (d.open_dt < tau) & (d.closed_dt < tau)]
    prev = d[(d.open_dt >= tau - pd.Timedelta(days=60)) & (d.open_dt < tau - pd.Timedelta(days=30))
             & (d.closed_dt < tau)]
    a = cur.groupby(group)["T"].median()
    b = prev.groupby(group)["T"].median()
    n = cur.groupby(group).size()
    r = np.log((a / b).dropna().clip(1e-3, 1e3))
    r = r[n.reindex(r.index).fillna(0) >= 50]
    return float(r.std()) if len(r) >= 3 else np.nan


def main(out_name="boston311_rq1.csv"):
    d = load()
    X = features(d)
    y_full = np.where(d["T"].notna(), (d["T"] > d.e).astype(float), np.nan)
    rows, t0 = [], time.time()
    taus = pd.date_range("2018-07-01", "2022-12-01", freq="MS")
    for tau in taus:
        win = ((d.open_dt >= tau - pd.Timedelta(days=W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        T = d["T"].to_numpy()
        e = d.e.to_numpy()
        closed_before = win & np.isfinite(T) & (T <= C)
        known = win & (closed_before | (e <= C))
        # 테스트 라벨: 미완료(2023-01-01까지)는 경과 > e 이면 1, 아니면 판정 불가 → 제외
        Cend = (END - d.open_dt).dt.total_seconds().to_numpy() / 86400
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete = X[te][ok], e[te][ok]
        yte = yte[ok].astype(int)
        lo = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        hi = np.where(closed_before[win], T[win], np.inf)
        # 척도: 도착 건 log T 의 잔차 대신 간단히 도착 건 log T 의 표준편차 절반(창마다 고정 규칙)
        scale = float(np.std(np.log(np.clip(T[closed_before], 1e-3, None))) * 0.5)
        preds = {}
        b = fit_aft(X[win], lo, hi, scale)
        preds["censored"] = aft_late(b, Xte, ete, scale)
        Ta = T[closed_before].clip(min=1e-3)
        b2 = fit_aft(X[closed_before], Ta, Ta, scale)
        preds["arrived"] = aft_late(b2, Xte, ete, scale)
        yk = np.where(closed_before, (T > e), True)[known].astype(int)
        preds["known"] = clf(X[known], yk, Xte)
        het = heterogeneity(d, tau)
        base = dict(tau=tau.date().isoformat(), n_train=int(win.sum()), n_unres=int((win & ~known).sum()),
                    n_test=int(len(yte)), late_rate=float(yte.mean()), het_dept=het, scale=scale)
        for k, p in preds.items():
            rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                         "pcoc": float(p.mean() / max(yte.mean(), 1e-6))})
        print(f"{tau.date()} n_train={win.sum()} late={yte.mean():.3f} "
              f"AUC c/a/k={rows[-3]['auc']:.3f}/{rows[-2]['auc']:.3f}/{rows[-1]['auc']:.3f} ({time.time()-t0:.0f}s)",
              flush=True)
        pd.DataFrame(rows).to_csv(OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
