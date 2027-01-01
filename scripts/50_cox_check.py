"""AFT 가 아닌 생존모형에서도 중도절단의 순위 이득이 나오는지(사전 등록 외 강건성 분석).

XGBoost Cox(survival:cox) 로 같은 판단 시점·같은 피처에서
  cox_censored : 창 안 전부, 미완료 건은 경과 C 에서 중도절단
  cox_arrived  : 판단 시점 이전에 끝난 건만
을 학습하고, Breslow 기저 누적위험으로 P(T > e | x) = exp(−H0(e)·exp(η)) 를 계산한다.
판단 시점은 각 도메인의 사전 등록 결과 파일에 있는 것을 그대로 쓴다(Boston 54, LaDe L = 24h 285, Meituan 주 분석).

실행: python scripts/50_cox_check.py boston|lade|meituan 출력.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/followup"


def load_mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_cox(X, t, event, seed=0):
    m = xgb.DMatrix(X, label=np.where(event, t, -t), enable_categorical=True)
    params = dict(objective="survival:cox", tree_method="hist", learning_rate=0.05, max_depth=6, min_child_weight=20,
                  subsample=0.8, colsample_bytree=0.8, seed=seed, nthread=2, max_cat_to_onehot=1)
    b = xgb.train(params, m, num_boost_round=300)
    eta = b.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    # Breslow: 사건 시각마다 1 / Σ_{위험집합} exp(η)
    order = np.argsort(t)
    ts, ev, r = t[order], event[order], np.exp(eta[order] - eta.max())
    risk = np.cumsum(r[::-1])[::-1]
    jumps = np.where(ev, 1 / risk, 0.0) * np.exp(-eta.max())
    return b, ts, np.cumsum(jumps)


def cox_late(model, Xte, ete):
    b, ts, H = model
    eta = b.predict(xgb.DMatrix(Xte, enable_categorical=True), output_margin=True)
    idx = np.searchsorted(ts, ete, side="right") - 1
    H0 = np.where(idx >= 0, H[np.clip(idx, 0, None)], 0.0)
    return np.exp(-H0 * np.exp(eta))  # P(T > e) = S(e): 기한 초과 확률


def evaluate(rows, base, yte, preds):
    for k, p in preds.items():
        rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                     "pcoc": float(p.mean() / yte.mean())})


def run_boston(out):
    bo = load_mod("bo", "40_boston311.py")
    d = bo.load()
    X = bo.features(d)
    taus = pd.read_csv(RES / "boston311_rq1.csv").tau.unique()
    rows, t0 = [], time.time()
    for tau in pd.to_datetime(taus):
        win = ((d.open_dt >= tau - pd.Timedelta(days=bo.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=bo.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        closed = win & np.isfinite(T) & (T <= C)
        Cend = (bo.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete, yte = X[te][ok], e[te][ok], yte[ok].astype(int)
        tw = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
        preds = {"cox_censored": cox_late(fit_cox(X[win], tw, closed[win]), Xte, ete),
                 "cox_arrived": cox_late(fit_cox(X[closed], T[closed].clip(min=1e-3), np.ones(closed.sum(), bool)),
                                         Xte, ete)}
        evaluate(rows, dict(tau=str(tau.date())), yte, preds)
        print(f"boston {tau.date()} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def run_window(name, d, X, taus, L_hours, test_minutes, rows, t0, unit_hours, key):
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    for tau in taus:
        te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=test_minutes))).to_numpy()
        win = ((d.a >= tau - pd.Timedelta(hours=L_hours)) & (d.a < tau)).to_numpy()
        C = (tau - d.a).dt.total_seconds().to_numpy() / 3600 / unit_hours
        closed = (d.p <= tau).to_numpy()
        cb = win & closed
        tw = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
        preds = {"cox_censored": cox_late(fit_cox(X[win], tw, closed[win]), X[te], e[te]),
                 "cox_arrived": cox_late(fit_cox(X[cb], T[cb].clip(min=1e-3), np.ones(cb.sum(), bool)), X[te], e[te])}
        evaluate(rows, {**key, "tau": str(tau)}, y[te], preds)
        print(f"{name} {key} {tau} ({time.time()-t0:.0f}s)", flush=True)


def run_lade(out, src):
    la = load_mod("la", "42_lade_prereg.py")
    res = pd.read_csv(RES / "lade_rq1.csv")
    res = res[res.L == 24]
    rows, t0 = [], time.time()
    import glob
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        d = la.load_city(f)
        city = d.city.iat[0]
        taus = pd.to_datetime(res[res.city == city].tau.unique())
        if len(taus) == 0:
            continue
        run_window("lade", d, la.features(d), taus, 24, la.TEST_H * 60, rows, t0, 1, {"city": city})
        pd.DataFrame(rows).to_csv(out, index=False)


def run_meituan(out):
    mt = load_mod("mt", "49_meituan_prereg.py")
    res = pd.read_csv(ROOT / "outputs/meituan_rq1.csv") if (ROOT / "outputs/meituan_rq1.csv").exists() \
        else pd.read_csv(RES / "meituan_rq1.csv")
    d = mt.load()
    rows, t0 = [], time.time()
    taus = pd.to_datetime(res[res.L == 2].tau.unique())
    run_window("meituan", d, mt.features(d), taus, 2, mt.TEST_MIN, rows, t0, 1 / 60, {})
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "boston":
        run_boston(out)
    elif cmd == "lade":
        run_lade(out, sys.argv[3] if len(sys.argv) > 3 else ROOT / "data/external/lade")
    elif cmd == "meituan":
        run_meituan(out)
