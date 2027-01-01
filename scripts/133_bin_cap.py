"""E29(docs/plan_E29_bin_cap.md): 위험 구간 상한을 학습 창 길이로 늘린 재학습.
사용: OMP_NUM_THREADS=1 python scripts/133_bin_cap.py {boston|boston2023|olist2018|lade|w180_boston|w180_boston2023}
출력: outputs/e29/<data>__<tau>.parquet (y, e, W, K, M, D)"""
import glob, importlib.util, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DST = F.OUT / "e29"; DST.mkdir(parents=True, exist_ok=True); name = sys.argv[1]; D1 = pd.Timedelta(days=1)


def fit_all(tag, tau, X, dur, cl, e, sets, te, y, cap):
    f = DST / f"{tag}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.parquet"; yt = y[te]
    if f.exists() or yt.sum() < 5 or (1 - yt).sum() < 5: return
    t0 = time.time(); r = {"data": tag, "tau": tau, "y": yt.astype(int), "e": e[te]}
    for nm, q in sets:
        m, _ = F.h.fit_dth(X[q].reset_index(drop=True), dur[q], cl[q], e[q], 1.0, cap); r[nm] = F.h.late_prob(m, X[te], e[te], 1.0, cap)
    pd.DataFrame(r).to_parquet(f, index=False); print(tag, tau, f"{time.time() - t0:.0f}s", flush=True)


if name in ("boston", "boston2023"):
    for tau, go in F.city311(name):
        X, dur, cl, e, win, C, te, y, _, _ = go()
        fit_all(name, tau, X, dur, cl, e, (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C)), ("D", cl)), te, y, 90)
elif name == "olist2018":
    for tau, go in F.olist2018():
        X, dur, cl, e, win, _, te, y, _, _, K, M = go()
        fit_all(name, tau, X, dur, cl, e, (("W", win), ("K", K), ("M", M), ("D", cl)), te, y, (pd.Timestamp(tau) - pd.Timestamp("2018-01-01")).days)
elif name.startswith("w180_"):
    n = name[5:]; o = F._load("b40", "40_boston311.py") if n == "boston" else F._load("b63", "63_boston2023_prereg.py"); d = o.load()
    b = o if n == "boston" else o.b; X = b.features(d); T, e, t = d["T"].to_numpy(), d.e.to_numpy(), d.open_dt
    end = o.END if n == "boston" else t.max().normalize() + D1; Cend = (end - t).dt.total_seconds().to_numpy() / 86400
    y = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="3MS") if n == "boston" else pd.date_range("2023-07-01", "2025-12-01", freq="3MS"):
        C = (tau - t).dt.total_seconds().to_numpy() / 86400; te = ((t >= tau) & (t < tau + b.TEST_DAYS * D1)).to_numpy() & np.isfinite(y)
        win = ((t >= tau - 180 * D1) & (t < tau)).to_numpy(); cl = win & np.isfinite(T) & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3)
        fit_all(name, str(tau.date()), X, dur, cl, e, (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))), te, y, 180)
else:
    L = F._load("l46", "46_lade_deadline_hazard.py"); L.lgbm = lambda seed=0: F.h.lgbm(seed); L.MAXB = 48; lade = L.lade
    want = pd.read_csv("results/followup/e19_lade.csv"); want = set(zip(want.data, want.tau.astype(str)))
    for f0 in sorted(glob.glob(str(F.ROOT / "data/external/lade/pickup_*.parquet"))):
        d = lade.load_city(f0); X = lade.features(d); T, e, lead = d["T"].to_numpy(), d.e.to_numpy(), X["lead"].to_numpy(); y = (T > e).astype(int); city = d.city.iat[0]
        for tau in sorted(pd.Timestamp(b) for a, b in want if a in (city, "lade_" + city)):
            f = DST / f"lade__{city}_{tau.date()}.parquet"
            if f.exists(): continue
            t0 = time.time(); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C)
            r = {"data": "lade_" + city, "tau": str(tau), "y": y[te], "e": e[te]}
            for nm, q in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C)), ("D", cl)):
                m = L.fit_dth(X[q], dur[q], cl[q], e[q], lead[q], rel=True); r[nm] = np.exp(L.log_surv(m, X[te], e[te], e[te], lead[te], rel=True))
            pd.DataFrame(r).to_parquet(f, index=False); print("lade", city, tau.date(), f"{time.time() - t0:.0f}s", flush=True)
