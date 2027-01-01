"""심사 의견에 따른 점검: 블록 평균의 t 구간, 창을 넘는 건에서 분류기의 예측 → results/tuned/e39_*.csv. 뒤의 것은 건별 예측(outputs/e33)이 있어야 다시 만든다."""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import t as T
from sklearn.metrics import roc_auc_score as A
R = "results/tuned/"; d = pd.read_csv(R + "main/e15_by_tau.csv"); rows = []
for n, b in (("olist2018", 5), ("olist2017", 3), ("boston2023", 3), ("boston", 12), ("philly", 26), ("meituan", 12)):
    g = d[d.set == n].sort_values("tau")
    for a, c in (("W", "K"), ("W", "M"), ("M", "K")):
        x = (g["auc_" + a] - g["auc_" + c]).to_numpy()
        for how, grp in (("block", np.arange(len(x)) // b),) + ((("year", g.tau.str[:4].to_numpy()),) if n in ("boston", "philly") else ()):
            m = pd.Series(x).groupby(grp).agg(["mean", "size"]); m = m[m["size"] >= m["size"].max() / 2]["mean"]; h = T.ppf(.975, len(m) - 1) * m.std() / len(m)**.5; rows.append(dict(set=n, contrast=a + c, group=how, size=b if how == "block" else 0, k=len(m), mean=m.mean(), lo=m.mean() - h, hi=m.mean() + h))
r = pd.DataFrame(rows); r.to_csv(R + "e39_t.csv", index=False); print(r.round(4).to_string())
if glob.glob("outputs/e33/*.parquet"):
    ch = pd.concat([pd.read_csv(R + f) for f in ("e33_choice.csv", "e33_choice_philly.csv")]).drop_duplicates(["set", "data", "tau"]); ch["tk"] = ch.tau.astype(str).str[:19]; out = []
    for n in ("boston", "boston2023", "philly"):
        q = []
        for f in sorted(glob.glob(f"outputs/e33/{n}__*.parquet")):
            g = pd.read_parquet(f); c = ch[(ch.set == n) & (ch.tk == str(g.tau.iat[0])[:19])].iloc[0]; p = {a: g[f"{a}_{int(c['c_' + a])}"].to_numpy(float) for a in ("W", "K", "cK", "cM")}; B = g.e.to_numpy() >= 90; y = g.y.to_numpy(); o = dict(nB=B.sum(), late=y[B].sum(), **{a: v[B].sum() for a, v in p.items()})
            o.update(inK=A(y[~B], p["W"][~B]) - A(y[~B], p["K"][~B]), incK=A(y[~B], p["W"][~B]) - A(y[~B], p["cK"][~B])); q.append(o)
        q = pd.DataFrame(q); out.append(dict(set=n, late=q.late.sum() / q.nB.sum(), **{a: q[a].sum() / q.nB.sum() for a in ("W", "K", "cK", "cM")}, in_WK=q.inK.mean(), in_WcK=q.incK.mean()))
    o = pd.DataFrame(out); o.to_csv(R + "e39_beyond_clf.csv", index=False); print(o.round(4).to_string())
# 임의효과 평균: 자료 7개, 출처 5개(두 Boston, 두 Olist 를 역분산으로 먼저 합침)
def pm_tau2(y, se):  # Paule-Mandel: 정밀도가 크게 다른 자료에서 DerSimonian-Laird 보다 덜 작게 나온다(E49)
    from scipy.optimize import brentq
    q = lambda t: (lambda w: (w * (y - (w * y).sum() / w.sum())**2).sum() - len(y) + 1)(1 / (se**2 + t)); return brentq(q, 0, 10 * np.var(y) + 1e-6) if q(0) > 0 else 0.


def hk(y, se):
    w = 1 / se**2; mu = (w * y).sum() / w.sum(); Q = (w * (y - mu)**2).sum(); n = len(y); t2 = pm_tau2(y, se); w = 1 / (se**2 + t2); mu = (w * y).sum() / w.sum(); h = T.ppf(.975, n - 1) * np.sqrt((w * (y - mu)**2).sum() / (n - 1) / w.sum()); return mu, mu - h, mu + h
sm = pd.read_csv(R + "main/e15_summary.csv").set_index("set"); cl = pd.read_csv(R + "e36_sample_model.csv").set_index("set"); out = []
for lab, q, k in (("W-K", sm, "WK"), ("W-M", sm, "WM"), ("cM-cK", cl, "cMcK")):
    y, se = q[k], (q[k + "_hi"] - q[k + "_lo"]) / 3.92; out.append(dict(contrast=lab, unit="data set", k=7, **dict(zip(("mean", "lo", "hi"), hk(y.to_numpy(), se.to_numpy()))))); g = pd.Series({"boston": "b", "boston2023": "b", "olist2018": "o", "olist2017": "o"}).reindex(y.index); g = g.where(g.notna(), y.index); w = 1 / se**2; ys = (w * y).groupby(g).sum() / w.groupby(g).sum(); ss = w.groupby(g).sum()**-.5; out.append(dict(contrast=lab, unit="source", k=5, **dict(zip(("mean", "lo", "hi"), hk(ys.to_numpy(), ss.to_numpy())))))
o = pd.DataFrame(out); o.to_csv(R + "e39_meta.csv", index=False); print(o.round(4).to_string())
from scipy.stats import spearmanr
yr = pd.read_csv(R + "e38_year.csv"); print("연도 12칸: 식", round(spearmanr(yr.pred, yr.WK)[0], 2), "pB 만", round(spearmanr(yr.pB, yr.WK)[0], 2), {n: round(spearmanr(g.pred, g.WK)[0], 2) for n, g in yr.groupby("set")})
b = pd.read_csv(R + "fixed/e18_summary.csv"); print(b[["set", "L"] + [c for c in b if "beyond" in c]].round(4).to_string())
