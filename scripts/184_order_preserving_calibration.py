"""E49(docs/plan_E47_simple_alternatives.md) 순서를 뒤집지 않는 보정으로 E47 을 다시 계산 → results/tuned/e49_summary.csv, e49_diff.csv, e49_by_tau.csv, e49_slope.csv
기호: o 절편만(주 보정), c 기울기를 맞추되 0 이하이면 절편만, + 앞선 E47 의 보정(기울기 제한 없음). 사용: python scripts/184_order_preserving_calibration.py"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as Tq
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
R = "results/tuned/"; B = 4000; BLOCK = dict(boston=3, boston2023=3, philly=7, dc=7); YEAR = dict(boston=12, boston2023=11, philly=26, dc=26); rng = np.random.default_rng(20270101)
RAW = {"cK": "cK", "cM": "cM", "cM180": "cM180", "cImp": "cImp", "W": "W"}; CAL = {a + k: a for a in ("cK", "cM", "cM180") for k in "oc+"}; ALL = ["cK", "cKo", "cKc", "cK+", "cM", "cMo", "cMc", "cM+", "cM180", "cM180o", "cM180c", "cM180+", "cImp", "W"]; SL = []; sg = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rec = lambda y, p: y[np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]].sum() / y.sum()


def thr(y, p, k):  # 과거 평가 건에서 순이득이 가장 큰 임계(scripts/166 과 같은 규칙)
    if len(y) < 200 or y.sum() < 10: return k
    o = np.argsort(-p, kind="stable"); v = np.r_[0, np.cumsum(y[o] - k)]; ps = p[o]; v[~np.r_[True, ps[:-1] != ps[1:], True]] = -np.inf; q = int(np.argmax(v)); return np.inf if q == 0 else -np.inf if q == len(ps) else (ps[q - 1] + ps[q]) / 2


def boot(x, b): x = np.asarray(x, float); n = len(x); ix = (rng.integers(0, max(n - b, 0) + 1, (B, int(np.ceil(n / b))))[..., None] + np.arange(b)).reshape(B, -1)[:, :n] % n; return [x.mean(), *np.quantile(x[ix].mean(1), [.025, .975, .05, .95])]


def verdict(r): return "equivalent" if r["lo90"] > -.01 and r["hi90"] < .01 else "higher" if r["lo"] > 0 else "lower" if r["hi"] < 0 else "inconclusive"


S, DF, BT = [], [], []
for name in ("boston", "boston2023", "philly", "dc"):
    D = []
    for f in sorted(glob.glob(f"outputs/e47/{name}__*.parquet")):
        b = Path(f).name; tau = b.split("__")[1][:10]; g = pd.read_parquet(f); r0 = pd.read_parquet(f"outputs/e40/{tau}.parquet" if name == "dc" else glob.glob(f"outputs/e33/{name}__{tau}*.parquet")[0]); r1 = pd.read_parquet(glob.glob(f"outputs/e42/{name}__{tau}*.parquet")[0])
        assert len(g) == len(r0) == len(r1) and (g.y.to_numpy() == r0.y.to_numpy()).all() and (g.y.to_numpy() == r1.y.to_numpy()).all()
        D.append((pd.Timestamp(tau), g.y.to_numpy(float), g.e.to_numpy(float), {a: np.stack([{"cM180": g, "cImp": r1}.get(a, r0)[f"{a}_{i}"].to_numpy(float) for i in range(6)]) for a in RAW}))
    pi = np.concatenate([d[1] for d in D]).mean(); kap = {m: m * pi / (1 - pi) / (1 + m * pi / (1 - pi)) for m in (.5, 4.)}; P = []; rows = []
    for j, (tau, y, e, p) in enumerate(D):
        m = [(D[i][0] + pd.to_timedelta(7 + D[i][2], unit="D")) <= tau for i in range(j)]; m = [np.asarray(x) for x in m]; yy = np.concatenate([D[i][1][m[i]] for i in range(j)]) if j else np.zeros(0); ee = np.concatenate([D[i][2][m[i]] for i in range(j)]) if j else np.zeros(0); ok = len(yy) >= 200 and yy.sum() >= 10; cur, past = {}, {}; L = e >= 90
        for a in RAW:
            if ok: q = np.clip(np.concatenate([D[i][3][a][:, m[i]] for i in range(j)], 1), 1e-6, 1 - 1e-6); c = int(np.argmin(-(yy * np.log(q) + (1 - yy) * np.log1p(-q)).mean(1)))
            else: c = 3
            cur[a] = p[a][c]; past[a] = np.concatenate([D[i][3][a][c, m[i]] for i in range(j)]) if j else np.zeros(0)
        r = dict(set=name, tau=str(tau.date()), n=len(y), beyond=L.mean(), cal_long=0)
        for k, a in CAL.items():
            v, pv = cur[a].copy(), past[a].copy()
            for b in (False, True):
                s, now = (ee >= 90) == b, L == b
                if s.sum() >= 200 and min(yy[s].sum(), (1 - yy[s]).sum()) >= 10:
                    l = LogisticRegression(C=1.).fit(lg(past[a][s])[:, None], yy[s]); k0, k1 = float(l.intercept_[0]), float(l.coef_[0, 0]); r["cal_long"] |= int(b); SL.append(dict(set=name, tau=r["tau"], method=a, long=b, slope=k1)) if k[-1] == "+" else None
                    if k[-1] == "o" or (k[-1] == "c" and k1 <= 0): k1 = 1.; z = lg(past[a][s]); k0 = brentq(lambda c_: sg(z + c_).sum() - yy[s].sum(), -40, 40)
                    pv[s] = sg(k0 + k1 * lg(past[a][s]))
                    if now.any(): v[now] = sg(k0 + k1 * lg(cur[a][now]))
            cur[k], past[k] = v, pv
        for a in ALL:
            v = cur[a]; r["auc_" + a] = A(y, v); r["rec_" + a] = rec(y, v); r["sum_" + a] = v.sum(); r["aucL_" + a] = A(y[L], v[L]) if 5 <= y[L].sum() <= L.sum() - 5 else np.nan
            for mm, kk in kap.items(): r[f"nb{mm:g}_{a}"] = 1000 * ((y - kk) * (v > thr(yy, past[a], kk))).mean()
        r["late"] = y.sum(); rows.append(r)
    t = pd.DataFrame(rows); BT.append(t); S += [dict(set=name, method=a, n=len(t), n_cal=int(t.cal_long.sum()), beyond=(t.beyond * t.n).sum() / t.n.sum(), auc=t["auc_" + a].mean(), aucL=t["aucL_" + a].mean(), rec=t["rec_" + a].mean(), level=t["sum_" + a].sum() / t.late.sum(), cheap=t["nb0.5_" + a].mean(), costly=t["nb4_" + a].mean()) for a in ALL]
    for a, b in (("W", "cMo"), ("W", "cMc"), ("W", "cM+"), ("W", "cM"), ("W", "cM180o"), ("W", "cM180"), ("W", "cKo"), ("cMo", "cK"), ("cMo", "cKo"), ("cMc", "cK"), ("cM", "cK"), ("cMo", "cM"), ("cKo", "cK"), ("cM180", "cM"), ("cM180o", "cMo"), ("cM180o", "cK"), ("W", "cK")):
        for sub in ("all", "cal"):
            u = t if sub == "all" else t[t.cal_long == 1]
            if len(u) < 8: continue
            o = dict(set=name, pair=f"{a} - {b}", dates=sub, n=len(u)); o.update(zip(("est", "lo", "hi", "lo90", "hi90"), boot(u["auc_" + a] - u["auc_" + b], BLOCK[name]))); o["verdict"] = verdict(o)
            x = (u["auc_" + a] - u["auc_" + b]).to_numpy(); q = pd.Series(x).groupby(np.arange(len(x)) // BLOCK[name]).agg(["mean", "size"]); q = q[q["size"] >= BLOCK[name] / 2]["mean"]; h = Tq.ppf(.975, len(q) - 1) * q.std() / len(q)**.5; o["t_lo"], o["t_hi"] = q.mean() - h, q.mean() + h
            o["rec"], o["rec_lo"], o["rec_hi"], *_ = boot(u["rec_" + a] - u["rec_" + b], BLOCK[name])
            for mm in ("0.5", "4"): o["nb" + mm], o[f"nb{mm}_lo"], o[f"nb{mm}_hi"], *_ = boot(u[f"nb{mm}_{a}"] - u[f"nb{mm}_{b}"], BLOCK[name])
            DF.append(o)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
s = pd.DataFrame(S); s.to_csv(R + "e49_summary.csv", index=False); d = pd.DataFrame(DF); d.to_csv(R + "e49_diff.csv", index=False); pd.concat(BT).to_csv(R + "e49_by_tau.csv", index=False); print(s.round(3).to_string()); print(d[["set", "pair", "dates", "n", "est", "lo", "hi", "verdict", "t_lo", "t_hi", "rec", "rec_lo", "rec_hi", "nb0.5", "nb0.5_lo", "nb0.5_hi", "nb4", "nb4_lo", "nb4_hi"]].round(3).to_string())

w = pd.DataFrame(SL); w.to_csv(R + "e49_slope.csv", index=False); print(w.groupby(["set", "method", "long"]).slope.agg(["size", "median", lambda x: (x <= 0).sum()]).round(3).to_string())
