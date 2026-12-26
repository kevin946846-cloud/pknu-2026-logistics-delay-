"""E15 표본 분해 전체 판단 시점(docs/plan_E15_full_decomp.md).
사용: OMP_NUM_THREADS=1 python scripts/98_full_decomp.py {boston|boston2023|meituan|olist2018|olist2017|philly|lade}
출력: outputs/e15/<data>__<tau>.parquet (건별: y, e, W, K, M, D). 이미 있는 판단 시점은 건너뛴다.
"""
import importlib.util
import glob
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
DST = OUT / "e15"


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


h = _load("h57", "57_deadline_hazard_all.py")


def order(x, passes=(0, 2, 1, 3)):
    x = list(x)
    return [t for o in passes for t in x[o::4]]


def city311(name):
    if name == "philly":
        o = _load("p81", "81_philly_prereg.py")
        d, a, end = o.load(), "requested_datetime", o.END
        taus = order(pd.date_range("2022-04-04", "2025-12-22", freq="W-MON", tz="UTC"))
        W, H, maxb = o.W_DAYS, o.TEST_DAYS, o.W_DAYS
    elif name == "boston":
        o = _load("b40", "40_boston311.py")
        d, a, end = o.load(), "open_dt", o.END
        taus = pd.date_range("2018-07-01", "2022-12-01", freq="MS")
        W, H, maxb = o.W_DAYS, o.TEST_DAYS, 60
    else:
        o = _load("b63", "63_boston2023_prereg.py")
        d, a = o.load(), "open_dt"
        end = d.open_dt.max().normalize() + pd.Timedelta(days=1)
        taus = pd.date_range("2023-04-01", "2025-12-01", freq="MS")
        W, H, maxb = o.b.W_DAYS, o.b.TEST_DAYS, 60
    X = (o if hasattr(o, "features") else o.b).features(d)
    T, e, t = d["T"].to_numpy(), d.e.to_numpy(), d[a]
    Cend = (end - t).dt.total_seconds().to_numpy() / 86400
    for tau in taus:
        def go(tau=tau):
            win = ((t >= tau - pd.Timedelta(days=W)) & (t < tau)).to_numpy()
            te = ((t >= tau) & (t < tau + pd.Timedelta(days=H))).to_numpy()
            C = (tau - t).dt.total_seconds().to_numpy() / 86400
            cl = win & np.isfinite(T) & (T <= C)
            y = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))
            te = te & np.isfinite(y)
            return X, np.where(cl, T, C).clip(min=1e-3), cl, e, win, C, te, y, 1.0, maxb
        yield tau.date().isoformat(), go


def meituan():
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d).drop(columns=["hour"])
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for hh in range(10, 22):
            tau = day + pd.Timedelta(hours=hh)
            def go(tau=tau):
                te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
                C = (tau - d.a).dt.total_seconds().to_numpy() / 60
                win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
                cl = win & (d.p <= tau).to_numpy()
                return X, np.where(cl, T, C).clip(min=1e-3), cl, e, win, C, te, (T > e).astype(float), 5.0, 36
            yield str(tau), go


def olist2017():
    o = _load("o85", "85_olist2017_prereg.py")
    d = o.load()
    X = o.features(d)
    T, e, y = d["T"].to_numpy(), d.e.to_numpy(), d.is_late.to_numpy().astype(float)
    ap, pu = d.order_approved_at, d.order_purchase_timestamp
    for tau in pd.date_range("2017-04-03", "2017-12-25", freq="W-MON"):
        def go(tau=tau):
            win = ((ap >= tau - pd.Timedelta(days=o.W_DAYS)) & (ap < tau)).to_numpy()
            te = ((pu >= tau) & (pu < tau + pd.Timedelta(days=o.TEST_DAYS))).to_numpy()
            C = (tau - ap).dt.total_seconds().to_numpy() / 86400
            cl = win & (T <= C)
            return X, np.where(cl, T, C).clip(min=1e-3), cl, e, win, C, te, y, 1.0, o.W_DAYS
        yield tau.date().isoformat(), go


def olist2018():
    sys.path.insert(0, str(ROOT))
    from src import config
    from src.data import add_label
    from src.external import build_competition_format, load_tables
    from src.features import build_features, feature_lists
    from src.survival import late_threshold_days, survival_targets
    o41 = _load("o41", "41_olist_future_prereg.py")
    df = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    X = build_features(df, "A", realtime=True)[sum(feature_lists("A", realtime=False, drop=o41.DRIFT), [])]
    dcol = config.DECISION_COL["A"]
    e = late_threshold_days(df, dcol)
    y = df.is_late.values.astype(float)
    for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"):
        def go(s=s):
            te = ((df.order_purchase_timestamp >= s) & (df.order_purchase_timestamp < s + pd.Timedelta(days=7))).values
            use, lower, _, done = survival_targets(df, dcol, s, "censored")
            K = survival_targets(df, dcol, s, "known")[0]
            M = survival_targets(df, dcol, s, "settled")[0]
            return X, lower, done & use, e, use, None, te, y, 1.0, 60, K, M
        yield s.date().isoformat(), go


def run_std(name, gen):
    for tau, go in gen:
        f = DST / f"{name}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
        yt = y[te]
        if yt.sum() < 5 or (1 - yt).sum() < 5 or win.sum() == 0:
            print(name, tau, "skip", flush=True)
            continue
        K, M = km if km else (win & (cl | (e <= C)), win & (e <= C))
        r = {"data": name, "tau": tau, "y": yt.astype(int), "e": e[te]}
        for nm, s in (("W", win), ("K", K), ("M", M), ("D", cl)):
            if nm == "W" and not REFIT_W:
                continue
            m, _ = h.fit_dth(X[s].reset_index(drop=True), dur[s], cl[s], e[s], BIN, MAXB)
            r[nm] = h.late_prob(m, X[te], e[te], BIN, MAXB)
            r["n_" + nm] = int(s.sum())
        pd.DataFrame(r).to_parquet(f, index=False)
        print(name, tau, f"{time.time()-t0:.0f}s", flush=True)


def run_lade(passes):
    L = _load("l46", "46_lade_deadline_hazard.py")
    L.lgbm = lambda seed=0: h.lgbm(seed)
    lade = L.lade
    for f0 in sorted(glob.glob(str(ROOT / "data/external/lade/pickup_*.parquet"))):
        d = lade.load_city(f0)
        X = lade.features(d)
        T, e, lead = d["T"].to_numpy(), d.e.to_numpy(), X["lead"].to_numpy()
        y = (T > e).astype(int)
        city = d.city.iat[0]
        for day in order(pd.date_range("2022-05-16", "2022-10-30", freq="2D"), passes):
            tau = day + pd.Timedelta(hours=12)
            f = DST / f"lade__{city}_{tau.date()}.parquet"
            if f.exists():
                continue
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            yt = y[te]
            if yt.sum() < 5 or (1 - yt).sum() < 5:
                continue
            t0 = time.time()
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            cl = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            cl = win & cl
            dur = np.where(cl, T, C)
            r = {"data": "lade_" + city, "tau": str(tau), "y": yt, "e": e[te]}
            for nm, s in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C)), ("D", cl)):
                m = L.fit_dth(X[s], dur[s], cl[s], e[s], lead[s], rel=True)
                r[nm] = np.exp(L.log_surv(m, X[te], e[te], e[te], lead[te], rel=True))
                r["n_" + nm] = int(s.sum())
            pd.DataFrame(r).to_parquet(f, index=False)
            print("lade", city, tau.date(), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    data = sys.argv[1]
    REFIT_W = len(sys.argv) > 2 and sys.argv[2] == "refitW"
    if data == "lade":
        for o in (0, 2, 1, 3):  # 바퀴 단위로 모든 도시를 돈다
            run_lade((o,))
    else:
        run_std(data, {"meituan": meituan, "olist2017": olist2017, "olist2018": olist2018}[data]()
                if data in ("meituan", "olist2017", "olist2018") else city311(data))
