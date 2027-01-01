"""E12 접수 시각 대리 피처의 직접 검증(docs/plan_E12_clock_proxy.md, 등록 외 탐색).

사용: python scripts/93_clock_proxy.py {boston|meituan}
출력: outputs/e12_<data>.csv (판단 시점 × 조작 × 모형 AUC)
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


h = _load("h57", "57_deadline_hazard_all.py")


def fit_pair(Xw, dur, closed, e, Xte, ete, BIN, MAXB):
    m, _ = h.fit_dth(Xw.reset_index(drop=True), dur, closed, e, BIN, MAXB)
    p_dl = h.late_prob(m, Xte, ete, BIN, MAXB)
    m2, _ = h.fit_dth(Xw[closed].reset_index(drop=True), dur[closed], closed[closed], e[closed], BIN, MAXB)
    p_cl = h.late_prob(m2, Xte, ete, BIN, MAXB)
    return p_dl, p_cl


def run_boston(out):
    b = _load("b40", "40_boston311.py")
    d = b.load()
    X = b.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    Cend = (b.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
    rows, t0 = [], time.time()
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS")[::3]:
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=b.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        closed_before = win & np.isfinite(T) & (T <= C)
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        yte = yte[ok].astype(int)
        dur = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        z = -C  # (접수 − τ)/일
        variants = {"inject_clock": X.assign(clock=z), "remove_proxy": X.drop(columns=["type", "queue"])}
        for v, Xv in variants.items():
            p_dl, p_cl = fit_pair(Xv[win], dur, closed_before[win], e[win], Xv[te][ok], e[te][ok], 1.0, 60)
            for mdl, p in (("dth_dl", p_dl), ("dth_closed", p_cl)):
                rows.append(dict(tau=tau.date().isoformat(), variant=v, model=mdl, auc=roc_auc_score(yte, p),
                                 pcoc=float(p.mean() / yte.mean())))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"boston {tau.date()} ({time.time()-t0:.0f}s)", flush=True)


def run_meituan(out):
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    rows, t0 = [], time.time()
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for hh in range(10, 22, 2):
            tau = day + pd.Timedelta(hours=hh)
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
            yte = y[te]
            if yte.sum() < mt.MIN_CLASS or (1 - yte).sum() < mt.MIN_CLASS:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 60
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
            dur = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
            p_dl, p_cl = fit_pair(X[win], dur, closed[win], e[win], X[te], e[te], 5.0, 36)
            for mdl, p in (("dth_dl", p_dl), ("dth_closed", p_cl)):
                rows.append(dict(tau=str(tau), variant="inject_hour", model=mdl, auc=roc_auc_score(yte, p),
                                 pcoc=float(p.mean() / yte.mean())))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"meituan {tau} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    data = sys.argv[1]
    {"boston": run_boston, "meituan": run_meituan}[data](OUT / f"e12_{data}.csv")
