"""E37-A(docs/plan_E37_loss_cost.md). 라벨 없이 계산한 확정 표본의 순위 손실 → results/tuned/e37_loss_*.csv"""
import glob, importlib.util, os
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr
def load(n, f): s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
S = load("s100", "scripts/100_e15_summary.py"); S.BLOCK["philly"] = 7; OUT = "results/tuned/"; pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
U, GW = np.polynomial.legendre.leggauss(40); U, GW = (U + 1) / 2, GW / 2


def settled(p, e, L, sig):
    """식 (4): 균등 접수, 로그정규 소요시간에서 확정 표본이 배우는 지연 확률. e >= L 이면 0."""
    p = np.clip(p, 1e-6, 1 - 1e-6); e = np.maximum(e, 1e-9); intF = e * (norm.cdf(np.log(U)[None, :] / sig + norm.ppf(1 - p)[:, None]) * GW).sum(1); return np.where(e < L, (L - e) / ((L - e) + intF) * p, 0.)


def wauc(s, a, b):
    """지연 가중치 a, 정시 가중치 b 인 가중 AUC(동점은 1/2)"""
    _, i = np.unique(s, return_inverse=True); A, B = np.bincount(i, a), np.bincount(i, b); return (A * (np.cumsum(B) - B / 2)).sum() / A.sum() / B.sum()


def parts(p, e, L, sig):
    s = settled(p, e, L, sig); full = wauc(p, p, 1 - p); o = dict(loss=full - wauc(s, p, 1 - p)); B = e >= L; o["beyond"] = full - wauc(np.where(B, 0., p), p, 1 - p); o["within"] = o["loss"] - o["beyond"]; o["pB"], o["nB"] = p[B].sum() / p.sum(), (1 - p[B]).sum() / (1 - p).sum()
    if B.any() and (~B).any():  # 정확한 분해의 검산
        W = lambda x, y: wauc(np.r_[p[x], p[y]], np.r_[p[x], np.zeros(y.sum())], np.r_[np.zeros(x.sum()), 1 - p[y]]); a, n = o["pB"], o["nB"]; f = a * n * (W(B, B) - .5) + a * (1 - n) * W(B, ~B) - (1 - a) * n * (1 - W(~B, B)); assert abs(f - o["beyond"]) < 1e-9, (f, o["beyond"])
    return o


# 통제 실험
T = load("s99", "scripts/99_theory_check.py"); W, SIG = T.W, T.SIG; rows = []
obs = pd.concat([pd.read_csv(OUT + "fixed/e21_sim_summary.csv").query("cond == 'base'"), pd.read_csv(OUT + "fixed/e35_sim_summary.csv")])
for c in ("base", 0., .5, 1., 1.5):
    rng = np.random.default_rng(1); n = 200000; x = rng.standard_normal((n, 2)); e = np.maximum(.4 * W * np.exp((.25 if c == "base" else .6) * rng.standard_normal(n)), .05 * W); e = np.minimum(e, .95 * W) if c == "base" else e; l = .5 * x[:, 0] + .3 * x[:, 1] + (0 if c == "base" else c) * (np.log(e) - np.log(.4 * W))
    lm = brentq(lambda a: (1 - norm.cdf((np.log(e) - a - l) / SIG)).mean() - .2, -3, 6); p = np.clip(1 - norm.cdf((np.log(e) - lm - l) / SIG), 1e-12, 1 - 1e-12); r = obs[obs.cond.astype(str) == str(c)].iloc[0]; rows.append(dict(cond=c, **parts(p, e, W, SIG), obs=r.WK, obs_lo=r.WK_lo, obs_hi=r.WK_hi))
r = pd.DataFrame(rows); r["ok"] = (r.loss - r.obs).abs() <= .005; r.to_csv(OUT + "e37_loss_sim.csv", index=False); print(r.round(4).to_string())
# 실제 자료: 전체 창의 예측을 p 로 쓴다
Ls = {"boston": 90, "boston2023": 90, "philly": 90, "meituan": 120, "olist2017": 90, "lade": 24}; t = pd.read_csv("tuned/results/followup/e15_by_tau.csv"); t["tk"] = t.data.astype(str) + "|" + t.tau.astype(str).str[:19]; rows = []
for f in sorted(glob.glob("tuned/outputs/e15/*.parquet")):
    n = os.path.basename(f).split("__")[0]; g = pd.read_parquet(f); k = f"{g.data.iat[0]}|{str(g.tau.iat[0])[:19]}"; q = t[(t.set == n) & (t.tk == k)]
    if q.empty: continue
    q = q.iloc[0]; L = Ls.get(n) or (pd.Timestamp(g.tau.iat[0]) - pd.Timestamp("2018-01-01")).days; o = dict(set=n, data=q.data, tau=q.tau, L=L, obs=q.auc_W - q.auc_K); p, e, y = g.W.to_numpy(float), g.e.to_numpy(float), g.y.to_numpy(float)
    for s in (1., .5, 2.): z = parts(np.clip(p, 1e-6, 1 - 1e-6), e, L, s); o.update({f"{a}_{s:g}": v for a, v in z.items()}); o[f"lab_{s:g}"] = wauc(p, y, 1 - y) - wauc(settled(p, e, L, s), y, 1 - y)
    rows.append(o)
d = pd.DataFrame(rows); d.to_csv(OUT + "e37_loss_by_tau.csv", index=False); out = []; rng = np.random.default_rng(S.SEED)
for n in S.BLOCK:
    g = d[d.set == n]; o = dict(set=n, n=len(g), obs=g.obs.mean(), pred=g.loss_1.mean()); o["pred_lo"], o["pred_hi"] = S.ci(g.assign(x=g.loss_1), "x", S.BLOCK[n], rng)[1:3]; o["rem"], o["rem_lo"], o["rem_hi"], *_ = S.ci(g.assign(x=g.obs - g.loss_1), "x", S.BLOCK[n], rng); o.update(beyond=g.beyond_1.mean(), within=g.within_1.mean(), pB=g.pB_1.mean(), nB=g.nB_1.mean(), pred_05=g["loss_0.5"].mean(), pred_2=g.loss_2.mean(), label=g.lab_1.mean(), rho_time=spearmanr(g.loss_1, g.obs)[0]); out.append(o)
r = pd.DataFrame(out); r.to_csv(OUT + "e37_loss_summary.csv", index=False); print(r.round(4).T.to_string()); print({c: round(spearmanr(r[c], r.obs)[0], 3) for c in ("pred", "pred_05", "pred_2", "label")})
# 사후 진단: 창을 넘는 건의 점수를 0 대신 rho p 로 둔다(rho 는 확정 표본의 실제 평균 예측에서 구하므로 예측이 아니다)
def partial(p, e, L, rho, a, b): return wauc(p, a, b) - wauc(np.where(e >= L, rho * p, settled(p, e, L, 1.)), a, b)
rows = []
for c in (0., .5, 1., 1.5):
    rng = np.random.default_rng(1); n = 200000; x = rng.standard_normal((n, 2)); e = np.maximum(.4 * W * np.exp(.6 * rng.standard_normal(n)), .05 * W); l = .5 * x[:, 0] + .3 * x[:, 1] + c * (np.log(e) - np.log(.4 * W)); lm = brentq(lambda a: (1 - norm.cdf((np.log(e) - a - l) / SIG)).mean() - .2, -3, 6); p = np.clip(1 - norm.cdf((np.log(e) - lm - l) / SIG), 1e-12, 1 - 1e-12); q = obs[(obs.cond.astype(str) == str(c))].iloc[0]; rho = q.K_b / q.late_b; rows.append(dict(set=f"sim b={c:g}", rho=rho, diag=partial(p, e, W, rho, p, 1 - p), obs=q.WK))
for n in ("boston", "boston2023", "philly", "lade"):
    v = []
    for f in sorted(glob.glob(f"tuned/outputs/e15/{n}__*.parquet")):
        g = pd.read_parquet(f); p, e, y = (g[k].to_numpy(float) for k in "Wey"); L = Ls[n]; B = e >= L; k = f"{g.data.iat[0]}|{str(g.tau.iat[0])[:19]}"
        if not ((t.set == n) & (t.tk == k)).any(): continue
        rho = g.K.to_numpy(float)[B].mean() / p[B].mean() if B.any() else 0.; v.append((rho, partial(p, e, L, rho, y, 1 - y), wauc(p, y, 1 - y) - wauc(g.K.to_numpy(float), y, 1 - y)))
    rows.append(dict(set=n, **dict(zip(("rho", "diag", "obs"), np.mean(v, 0)))))
z = pd.DataFrame(rows); z.to_csv(OUT + "e37_loss_diag.csv", index=False); print(z.round(4).to_string())
