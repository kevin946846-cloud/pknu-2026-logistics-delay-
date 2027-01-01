"""E42(docs/plan_E42_classifier_baselines.md). 사용: OMP_NUM_THREADS=1 python scripts/169_clf_baselines.py <data|dc> ; 출력: outputs/e42/<data>__<tau>.parquet"""
import glob, importlib.util, re, sys, time, warnings
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore"); HERE = Path(__file__).parent


def mod(n, f): s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


H = mod("m146", "146_tuned_main.py"); F = H.F; DST = F.OUT / "e42"; DST.mkdir(parents=True, exist_ok=True); fn = lambda n, t: f"{n}__{re.sub('[^0-9A-Za-z-]', '_', t)}.parquet"


def one(P, y, w):  # 전체 창 위험 모형 한 설정(15/200/300)
    lv, mc = H.CFG[1]; ds = lgb.Dataset(P, y, weight=w, params={"feature_pre_filter": False, "verbose": -1})
    return [lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=lv, min_data_in_leaf=min(mc, max(20, len(y) // 50)), bagging_fraction=.8, bagging_freq=1, feature_fraction=.8, feature_pre_filter=False, seed=0, num_threads=1, verbose=-1), ds, 300)]


def logS(m, X, e, t, BIN, MAXB, lead):  # log S(t | x, 약속 e)
    x = t / BIN; full = np.floor(x).astype(int); nb = np.minimum(full + 1, MAXB); rep = np.repeat(np.arange(len(t)), nb); k = np.concatenate([np.arange(n) for n in nb]); w = np.where(k < full[rep], 1., x[rep] - full[rep]); cap = (k == MAXB - 1) & (full[rep] >= MAXB - 1); w[cap] = x[rep][cap] - (MAXB - 1)
    return np.bincount(rep, w * np.log1p(-np.clip(m.predict(H.expand(X.iloc[rep], k, e[rep], None if lead is None else lead[rep], BIN)), 1e-6, 1 - 1e-6)), len(t))


def logit(X, y, w, Z):
    c = [a for a in X if str(X[a].dtype) in ("category", "object", "str", "string")]; n = [a for a in X if a not in c]; q = lambda D: D.assign(**{a: D[a].astype(str) for a in c}).replace([np.inf, -np.inf], np.nan)
    m = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), c), ("n", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), n)]), LogisticRegression(C=1., max_iter=300)); m.fit(q(X), y, logisticregression__sample_weight=w); return m.predict_proba(q(Z))[:, 1]


def run(name, tau, ref, X, dur, cl, e, win, C, K, M, te, y, BIN, MAXB, lead=None):
    f = DST / fn(name, tau); g = pd.read_parquet(ref); assert len(g) == te.sum() and (g.y.to_numpy() == y[te].astype(int)).all() and np.allclose(g.e, e[te]), (name, tau)
    t0 = time.time(); r = {"data": g.data if "data" in g else name, "tau": g.tau, "y": g.y, "e": g.e}; lab = np.where(cl, dur > e, True).astype(float); Z = X[te]; pred = lambda ms: [m.predict(Z, num_iteration=t).astype("float32") for m in ms for t in H.TREES]
    age = np.sort(C[win]); w = 1 / np.maximum(1 - np.searchsorted(age, np.minimum(np.where(cl, dur, np.inf), e)[K], side="left") / len(age), .02)
    for i, p in enumerate(pred(H.boosters(X[K].reset_index(drop=True), lab[K], w))): r[f"cKw_{i}"] = p
    pe = win & ~K; ld = lambda s: None if lead is None else lead[s]; H0 = H.boosters; H.boosters = one
    try: h = H.fit(X[win], dur[win], cl[win], e[win], BIN, MAXB, ld(win))[0]
    finally: H.boosters = H0
    if pe.any(): q = np.exp(np.minimum(logS(h, X[pe], e[pe], e[pe], BIN, MAXB, ld(pe)) - logS(h, X[pe], e[pe], dur[pe], BIN, MAXB, ld(pe)), 0)); XX = pd.concat([X[K], X[pe], X[pe]], ignore_index=True); yy = np.r_[lab[K], np.ones(pe.sum()), np.zeros(pe.sum())]; ww = np.clip(np.r_[np.ones(K.sum()), q, 1 - q], 1e-6, None)
    else: XX, yy, ww, q = X[K].reset_index(drop=True), lab[K], np.ones(K.sum()), np.zeros(1)
    for a in X: XX[a] = XX[a].astype(X[a].dtype)
    for i, p in enumerate(pred(H.boosters(XX, yy, ww))): r[f"cImp_{i}"] = p
    r["lK"], r["lM"], r["lKw"] = logit(X[K], lab[K], None, Z), logit(X[M], lab[M], None, Z), logit(X[K], lab[K], w, Z); r["n_pend"], r["q_pend"], r["wmax"] = int(pe.sum()), float(q.mean()), float(w.max())
    pd.DataFrame(r).to_parquet(f, index=False); print(name, tau, f"{time.time() - t0:.0f}s", flush=True)


def main(name):
    if name == "dc":
        P = mod("p121", "121_dc311_prereg.py"); d = P.load(); X = P.features(d); T, e, a = d["T"].to_numpy(), d.e.to_numpy(), d.ADDDATE; END = pd.concat([d.ADDDATE, d.RESOLUTIONDATE]).max().normalize(); Cend = (END - a).dt.total_seconds().to_numpy() / 86400; y = np.where(np.isfinite(T), (T > e).astype(float), 1.)
        for tau in P.TAUS:
            ref = F.OUT / "e40" / f"{tau.date()}.parquet"
            if (DST / fn("dc", str(tau.date()))).exists() or not ref.exists(): continue
            win = ((a >= tau - pd.Timedelta(days=90)) & (a < tau)).to_numpy(); C = (tau - a).dt.total_seconds().to_numpy() / 86400; te = ((a >= tau) & (a < tau + pd.Timedelta(days=7))).to_numpy() & (e < Cend); cl = win & np.isfinite(T) & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3)
            run("dc", str(tau.date()), ref, X, dur, cl, e, win, C, win & (cl | (e <= C)), win & (e <= C), te, y, 1., 90)
    elif name == "lade":
        L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; have = [Path(f).stem.split("__")[1] for f in glob.glob("outputs/e33/lade__*.parquet")]
        for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
            d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(float)
            for f in sorted(glob.glob("outputs/e33/lade__*.parquet")):
                g = pd.read_parquet(f, columns=["data", "tau"]); tau = pd.Timestamp(g.tau.iat[0])
                if g.data.iat[0] != "lade_" + city or (DST / Path(f).name).exists(): continue
                te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C)
                run(name, f"{city}|{tau}", f, X, dur, cl, e, win, C, win & (cl | (e <= C)), win & (e <= C), te, y, L.BIN, int(round(24 / L.BIN)), lead)
    else:
        is311 = name in ("boston", "boston2023", "philly"); gen = F.city311(name) if is311 else getattr(F, name)()
        if name == "olist2018":
            from src import config
            from src.external import build_competition_format, load_tables
            AP = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03").sort_values("order_purchase_timestamp").reset_index(drop=True)[config.DECISION_COL["A"]]
        for tau, go in gen:
            ref = F.OUT / "e33" / fn(name, tau)
            if not ref.exists() or (DST / ref.name).exists(): continue
            X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
            if is311: q = dict(zip(go.__code__.co_freevars, [c.cell_contents for c in go.__closure__])); te = te & (e < q["Cend"]); MAXB = 90
            if name == "olist2018": MAXB = (pd.Timestamp(tau) - pd.Timestamp("2018-01-01")).days; C = (pd.Timestamp(tau) - AP).dt.total_seconds().to_numpy() / 86400
            K, M = km if km else (win & (cl | (e <= C)), win & (e <= C)); run(name, tau, ref, X, dur, cl, e, win, C, K, M, te, y, BIN, MAXB)


if __name__ == "__main__": main(sys.argv[1])
