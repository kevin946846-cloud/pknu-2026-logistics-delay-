"""E33(docs/plan_E33_tuned_main.md). 사용: OMP_NUM_THREADS=1 python scripts/146_tuned_main.py <data>
출력: outputs/e33/<data>__<tau>.parquet (y, e, <표본>_<설정 번호>)"""
import glob, importlib.util, re, sys, time
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DST = F.OUT / "e33"; DST.mkdir(parents=True, exist_ok=True)
CFG = [(63, 50), (15, 200), (7, 500)]; TREES = (100, 300)  # 번호 = 2*i + (나무 300이면 1)


def boosters(P, y, w=None):
    ds = lgb.Dataset(P, y, weight=w, params={"feature_pre_filter": False, "verbose": -1}, free_raw_data=False).construct(); out = []
    for lv, mc in CFG:
        p = dict(objective="binary", learning_rate=.05, num_leaves=lv, min_data_in_leaf=min(mc, max(20, len(y) // 50)), bagging_fraction=.8, bagging_freq=1, feature_fraction=.8, feature_pre_filter=False, seed=0, num_threads=1, verbose=-1)
        out.append(lgb.train(p, ds, max(TREES)))
    return out


def expand(X, k, e, lead, BIN):
    P = X.reset_index(drop=True); P["k"] = k; P["to_deadline"] = e - k * BIN
    if lead is not None: P["to_winstart"] = lead - k * BIN
    return P


def fit(X, dur, ev, e, BIN, MAXB, lead=None):
    nb = np.minimum(np.ceil(np.maximum(dur, 1e-6) / BIN).astype(int), MAXB); rep = np.repeat(np.arange(len(dur)), nb); k = np.concatenate([np.arange(n) for n in nb]); last = np.cumsum(nb) - 1
    y = np.zeros(len(rep)); inside = dur <= MAXB * BIN; y[last] = ev & inside; w = np.ones(len(rep)); c = ~ev & inside; w[last[c]] = np.clip(dur[c] / BIN - (nb[c] - 1), 1e-6, 1)
    return boosters(expand(X.iloc[rep], k, e[rep], None if lead is None else lead[rep], BIN), y, w)


def late(ms, X, e, BIN, MAXB, lead=None):
    x = e / BIN; full = np.floor(x).astype(int); nb = np.minimum(full + 1, MAXB); rep = np.repeat(np.arange(len(e)), nb); k = np.concatenate([np.arange(n) for n in nb])
    w = np.where(k < full[rep], 1., x[rep] - full[rep]); cap = (k == MAXB - 1) & (full[rep] >= MAXB - 1); w[cap] = x[rep][cap] - (MAXB - 1)
    P = expand(X.iloc[rep], k, e[rep], None if lead is None else lead[rep], BIN); o = []
    for m in ms:
        for t in TREES: o.append(np.exp(np.bincount(rep, w * np.log1p(-np.clip(m.predict(P, num_iteration=t), 1e-6, 1 - 1e-6)), len(e))))
    return o


def run(name, tau, data, X, dur, cl, e, win, K, M, te, y, BIN, MAXB, lead=None):
    f = DST / f"{name}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.parquet"; yt = y[te]
    if f.exists() or yt.sum() < 5 or (1 - yt).sum() < 5: return
    t0 = time.time(); r = {"data": data, "tau": tau.split("|")[-1], "y": yt.astype(int), "e": e[te]}
    for nm, S in (("W", win), ("K", K), ("M", M), ("D", cl)):
        ls = None if lead is None else lead[S]; ms = fit(X[S], dur[S], cl[S], e[S], BIN, MAXB, ls)
        for i, p in enumerate(late(ms, X[te], e[te], BIN, MAXB, None if lead is None else lead[te])): r[f"{nm}_{i}"] = p.astype("float32")
        r["n_" + nm] = int(S.sum())
    lab = np.where(cl, dur > e, True).astype(float)
    for nm, S in (("cK", K), ("cM", M)):
        i = 0
        for m in boosters(X[S].reset_index(drop=True), lab[S]):
            for t in TREES: r[f"{nm}_{i}"] = m.predict(X[te], num_iteration=t).astype("float32"); i += 1
    pd.DataFrame(r).to_parquet(f, index=False); print(name, tau, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "lade":
        L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; have = [Path(f).stem.split("__")[1].rsplit("_", 1) for f in glob.glob("outputs/e15/lade__*.parquet")]
        for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
            d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(float)
            for day in sorted(b for a, b in have if a == city):
                tau = pd.Timestamp(day) + pd.Timedelta(hours=12); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
                win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C)
                run(name, f"{city}|{tau}", "lade_" + city, X, dur, cl, e, win, win & (cl | (e <= C)), win & (e <= C), te, y, L.BIN, int(round(24 / L.BIN)), lead)
    else:
        is311 = name in ("boston", "boston2023", "philly"); gen = F.city311(name) if is311 else getattr(F, name)()
        if name == "philly": keep = {t.date().isoformat() for t in F.order(pd.date_range("2022-04-04", "2025-12-22", freq="W-MON"), (0, 2))}
        for tau, go in gen:
            if name == "philly" and tau not in keep: continue
            if (DST / f"{name}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.parquet").exists(): continue
            X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
            if is311: q = dict(zip(go.__code__.co_freevars, [c.cell_contents for c in go.__closure__])); te = te & (e < q["Cend"]); MAXB = 90
            if name == "olist2018": MAXB = (pd.Timestamp(tau) - pd.Timestamp("2018-01-01")).days
            K, M = km if km else (win & (cl | (e <= C)), win & (e <= C)); run(name, tau, name, X, dur, cl, e, win, K, M, te, y, BIN, MAXB)
