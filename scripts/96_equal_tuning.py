"""E14 같은 예산의 시간순 튜닝 비교(docs/plan_E14_equal_tuning.md, 등록 외 탐색).
사용: python scripts/96_equal_tuning.py {boston|meituan}   출력: outputs/e14_<data>.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
GRID = [(15, 150), (15, 300), (63, 150), (63, 300)]
REG = (63, 300)


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


h = _load("h57", "57_deadline_hazard_all.py")


def mk(cfg):
    return lgb.LGBMClassifier(n_estimators=cfg[1], learning_rate=0.05, num_leaves=cfg[0], min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=1)


def fit_all(Xw, dur, closed, e, mature, ymat, Xte, ete, BIN, MAXB):
    out = {}
    for cfg in GRID:
        h.lgbm = lambda seed=0, c=cfg: mk(c)
        m, _ = h.fit_dth(Xw.reset_index(drop=True), dur, closed, e, BIN, MAXB)
        out[("hazard", cfg)] = h.late_prob(m, Xte, ete, BIN, MAXB)
        c = mk(cfg)
        c.fit(Xw[mature], ymat)
        out[("mature", cfg)] = c.predict_proba(Xte)[:, 1]
    return out


def auc(y, p, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def run(data, steps, out):
    rows, prev, t0 = [], None, time.time()
    for step in steps():
        tau, Xw, dur, closed, e, mature, ymat, Xte, ete, yte, settle = step
        P = fit_all(Xw, dur, closed, e, mature, ymat, Xte, ete, *BINS[data])
        if prev is not None:
            ptau, pP, pyte, psettle = prev
            known = psettle <= tau  # 직전 테스트 건 가운데 지금까지 확정된 건
            for model in ("hazard", "mature"):
                sc = {cfg: auc(pyte, pP[(model, cfg)], known) for cfg in GRID}
                best = max(GRID, key=lambda c: (-1 if np.isnan(sc[c]) else sc[c]))
                rows.append(dict(tau=str(tau), model=model, chosen=str(best), auc_tuned=auc(yte, P[(model, best)]),
                                 auc_reg=auc(yte, P[(model, REG)]),
                                 **{f"auc_{c[0]}_{c[1]}": auc(yte, P[(model, c)]) for c in GRID}))
            pd.DataFrame(rows).to_csv(out, index=False)
        prev = (tau, P, yte, settle)
        print(f"{data} {tau} ({time.time()-t0:.0f}s)", flush=True)


def boston_steps():
    b = _load("b40", "40_boston311.py")
    d = b.load()
    X = b.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    Cend = (b.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS")[::3]:
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=b.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        closed_before = win & np.isfinite(T) & (T <= C)
        y_all = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))
        ok = np.isfinite(y_all[te])
        dur = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        mature = (e <= C)[win]
        ymat = np.where(closed_before, (T > e), True)[win][mature].astype(int)
        settle_days = np.minimum(np.where(np.isfinite(T), T, np.inf), e)[te][ok]  # 확정까지 걸리는 일수
        settle = d.open_dt[te][ok] + pd.to_timedelta(settle_days, unit="D")
        yield (tau, X[win], dur, closed_before[win], e[win], mature, ymat, X[te][ok], e[te][ok],
               y_all[te][ok].astype(int), settle.to_numpy())


def meituan_steps():
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d).drop(columns=["hour"])
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for hh in range(10, 22, 2):
            tau = day + pd.Timedelta(hours=hh)
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
            if y[te].sum() < mt.MIN_CLASS or (1 - y[te]).sum() < mt.MIN_CLASS:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 60
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
            dur = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
            mature = (e <= C)[win]
            settle = np.minimum(d.p[te].to_numpy(), d.dl[te].to_numpy())
            yield (tau, X[win], dur, closed[win], e[win], mature, y[win][mature], X[te], e[te], y[te], settle)


BINS = {"boston": (1.0, 60), "meituan": (5.0, 36)}

if __name__ == "__main__":
    data = sys.argv[1]
    run(data, {"boston": boston_steps, "meituan": meituan_steps}[data], OUT / f"e14_{data}.csv")
