"""E38-3(docs/plan_E38_review3.md). fixed/ 에서 TUNE_CFG 를 주고 실행: python scripts/162_unexplained.py {olist2017|lade}"""
import glob, importlib.util, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
name, out = sys.argv[1], []; LWIN = 24 if name == "lade" else 90; FAST = "fast" in sys.argv  # fast: 피처 제거는 건너뛰고 창 안 손실만 다시 잰다


def wauc(s_, a, b): _, i = np.unique(s_, return_inverse=True); X, Y = np.bincount(i, a), np.bincount(i, b); return (X * (np.cumsum(Y) - Y / 2)).sum() / X.sum() / Y.sum()


def arrival_rank(X, C):  # 최근 접수(경과가 중앙값보다 짧음)를 맞히는 분류기의 AUC(3분의 1 보류)와 피처의 이득 순위
    y = (C < np.median(C)).astype(int); r = np.random.default_rng(0).random(len(y)) < 2 / 3; m = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=50, learning_rate=.1, verbose=-1, n_jobs=1, random_state=0, importance_type="gain").fit(X[r], y[r])
    return A(y[~r], m.predict_proba(X[~r])[:, 1]), [c for _, c in sorted(zip(-m.feature_importances_, X.columns))]


def run(tag, r, fit, prob, haz, X, T, e, C, win, te, y, BIN, rng):
    cl = win & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3); S = {"W": win, "K": win & (cl | (e <= C)), "M": win & (e <= C)}; m = {a: fit(X[q], dur[q], cl[q], e[q], q) for a, q in S.items()}
    I = e[te] < LWIN
    for a in S: p = prob(m[a], X[te], e[te], te); r[f"{tag}_{a}"] = A(y[te], p); r[f"in_{tag}_{a}"] = A(y[te][I], p[I]) if 0 < y[te][I].sum() < I.sum() else np.nan
    if haz is None: return
    both = win | te; ix = np.where(both)[0]; H = np.clip(haz(m["W"], X[both], e[both], both), 1e-6, 1 - 1e-6); LS = np.cumsum(np.log1p(-H), 1); u = np.log(rng.uniform(size=len(ix)))
    k = (LS > u[:, None]).sum(1); prev = np.where(k > 0, LS[np.arange(len(ix)), np.maximum(k - 1, 0)], 0.); kk = np.minimum(k, H.shape[1] - 1); step = np.log1p(-H[np.arange(len(ix)), kk]); Ts = (k + (u - prev) / step) * BIN; T2 = np.full(len(T), np.nan); T2[ix] = Ts  # 마지막 구간 뒤에는 그 위험을 이어 쓴다
    pt = prob(m["W"], X[te], e[te], te); cl2 = win & (T2 <= C); d2 = np.where(cl2, T2, C).clip(min=1e-3)
    for a, q in {"W": win, "K": win & (cl2 | (e <= C)), "M": win & (e <= C)}.items(): p = prob(fit(X[q], d2[q], cl2[q], e[q], q), X[te], e[te], te); r[f"sim_{tag}_{a}"] = wauc(p, pt, 1 - pt); r[f"simin_{tag}_{a}"] = wauc(p[I], pt[I], 1 - pt[I]); r[f"simlvl_{tag}_{a}"] = p.mean() / pt.mean()


def save(r): out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e38_unexplained_{name}{'_in' if FAST else ''}.csv", index=False); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


rng = np.random.default_rng(38)
if name == "olist2017":
    done = set(pd.read_csv("results/followup/e15_by_tau.csv").query("set == 'olist2017'").tau.astype(str).str[:10])
    for tau, go in F.olist2017():
        if tau not in done: continue
        X, dur, cl, e, win, C, te, y, BIN, MAXB = go(); T = np.where(cl, dur, np.inf); au, rk = arrival_rank(X[win], C[win]); r = dict(data=name, tau=tau, arrival=au, top="|".join(rk[:3]))
        fit = lambda Z, d, c, ee, q: F.h.fit_dth(Z.reset_index(drop=True), d, c, ee, BIN, MAXB)[0]; prob = lambda m, Z, ee, q: F.h.late_prob(m, Z, ee, BIN, MAXB)
        def haz(m, Z, ee, q):
            B = Z.reset_index(drop=True); H = []
            for k in range(MAXB): P = B.copy(); P["k"] = k; P["to_deadline"] = ee - k * BIN; H.append(m.predict_proba(P)[:, 1])
            return np.array(H).T
        run("all", r, fit, prob, haz, X, T, e, C, win, te, y, BIN, rng)
        for j in (() if FAST else (1, 3)): run(f"drop{j}", r, fit, prob, None, X.drop(columns=rk[:j]), T, e, C, win, te, y, BIN, rng)
        save(r)
else:
    L = F._load("l46", "46_lade_deadline_hazard.py"); L.lgbm = lambda seed=0: F.h.lgbm(seed); lade = L.lade; PX = ["hour", "dow", "load2h"]; pick = [t.split("|") for t in pd.read_csv("results/followup/e20_lade.csv").tau]
    for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
        fit = lambda Z, du, c, ee, q: L.fit_dth(Z, du, c, ee, lead[q], rel=True); prob = lambda m, Z, ee, q: np.exp(L.log_surv(m, Z, ee, ee, lead[q], rel=True))
        def haz(m, Z, ee, q):
            B = Z.reset_index(drop=True); H = []
            for k in range(L.MAXB): P = B.copy(); P["k"] = k; H.append(m.predict_proba(L.add_rel(P, ee, lead[q]))[:, 1])
            return np.array(H).T
        for c, ts in pick:
            if c != city: continue
            tau = pd.Timestamp(ts); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            Z = X.drop(columns=PX); au, rk = arrival_rank(Z[win], C[win]); r = dict(data=city, tau=ts, arrival0=arrival_rank(X[win], C[win])[0], arrival=au, top="|".join(rk[:3])); run("all", r, fit, prob, haz, Z, T, e, C, win, te, y, L.BIN, rng)
            for j in (() if FAST else (1, 3)): run(f"drop{j}", r, fit, prob, None, Z.drop(columns=rk[:j]), T, e, C, win, te, y, L.BIN, rng)
            save(r)
