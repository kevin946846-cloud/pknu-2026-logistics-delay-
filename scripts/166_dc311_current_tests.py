"""E40 가설 판정(docs/preregistration_E40_dc311_current.md 4절) → results/tuned/e40[_all]_tests.csv, _by_tau.csv, _choice.csv
사용: python scripts/166_dc311_current_tests.py            입력 outputs/e40 (ALL=1 이면 outputs/e40_all, SELFTEST=1 이면 outputs/e40_selftest, 저장하지 않음)
      DEVCHECK=boston python scripts/166_...              이미 본 자료(outputs/e33)로 앞선 결과가 그대로 나오는지만 확인, 저장하지 않음"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[1]; TEST, ALL, DEV = os.environ.get("SELFTEST") == "1", os.environ.get("ALL") == "1", os.environ.get("DEVCHECK")
L, HOR, BLOCK, B, DEF, SM = 90, 7, 3 if DEV in ("boston", "boston2023") else 7, 4000, 3, ("W", "K", "M", "cK", "cM"); rng = np.random.default_rng(20261228)
files = sorted(glob.glob(str(ROOT / "outputs" / (f"e33/{DEV}__*" if DEV else "e40_selftest/*" if TEST else "e40_all/*" if ALL else "e40/*")))); assert files, "예측 파일이 없습니다"
D = [pd.read_parquet(f) for f in files]; D.sort(key=lambda g: str(g.tau.iat[0])); tau = [pd.Timestamp(str(g.tau.iat[0])[:10]) for g in D]; Y = [g.y.to_numpy(float) for g in D]; E = [g.e.to_numpy(float) for g in D]
mat = [(t + pd.to_timedelta(HOR + e, unit="D")).to_numpy().astype("datetime64[ns]") for t, e in zip(tau, E)]
rec = lambda y, p: y[np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]].sum() / y.sum()


def wauc(s, a, b): _, i = np.unique(s, return_inverse=True); p, q = np.bincount(i, a), np.bincount(i, b); return (p * (np.cumsum(q) - q / 2)).sum() / p.sum() / q.sum()


u, gw = np.polynomial.legendre.leggauss(40); u, gw = (u + 1) / 2, gw / 2
def settled(p, e):  # 본문 식 (4)와 명제 1: 균등 접수, 척도 1 의 로그정규
    intF = e * (norm.cdf(np.log(u)[None, :] + norm.ppf(1 - p)[:, None]) * gw).sum(1); return np.where(e < L, (L - e) / ((L - e) + intF) * p, 0.)


def pick(j, crit):  # 판단 시점 j 의 표본별 설정. 기한까지 모두 지난 앞선 평가 건만 쓴다(scripts/147 과 같은 규칙)
    now = np.datetime64(tau[j]); m = [mat[i] <= now for i in range(j)]; n, l = sum(x.sum() for x in m), sum(Y[i][m[i]].sum() for i in range(j)); c = {}
    for a in SM:
        if n < 200 or l < 10: c[a] = DEF; continue
        v = []
        for k in range(6):
            if crit == "logloss": q = np.clip(np.concatenate([D[i][f"{a}_{k}"].to_numpy(float)[m[i]] for i in range(j)]), 1e-6, 1 - 1e-6); yy = np.concatenate([Y[i][m[i]] for i in range(j)]); v.append((yy * np.log(q) + (1 - yy) * np.log1p(-q)).mean())
            else: v.append(np.mean([A(Y[i][m[i]], D[i][f"{a}_{k}"].to_numpy(float)[m[i]]) for i in range(j) if 5 <= Y[i][m[i]].sum() <= m[i].sum() - 5] or [0.]))
        c[a] = int(np.argmax(v)) if len(set(v)) > 1 else DEF
    return c


def threshold(j, a, k, ch):  # 과거 확정 평가 건에서 순이득이 가장 큰 임계(전원 개입과 무개입 포함)
    now = np.datetime64(tau[j]); m = [mat[i] <= now for i in range(j)]; yy = np.concatenate([Y[i][m[i]] for i in range(j)]) if j else np.array([])
    if len(yy) < 200 or yy.sum() < 10: return k
    pp = np.concatenate([D[i][f"{a}_{ch[i][a]}"].to_numpy(float)[m[i]] for i in range(j)]); o = np.argsort(-pp, kind="stable"); v = np.r_[0, np.cumsum(yy[o] - k)]; ps = pp[o]; v[~np.r_[True, ps[:-1] != ps[1:], True]] = -np.inf; q = int(np.argmax(v)); return np.inf if q == 0 else -np.inf if q == len(ps) else (ps[q - 1] + ps[q]) / 2


CH = {c: [pick(j, c) for j in range(len(D))] for c in ("logloss", "auc")}; pi = np.concatenate(Y).mean(); kap = {m: m * pi / (1 - pi) / (1 + m * pi / (1 - pi)) for m in (.5, 4.)}; rows = []
for j, g in enumerate(D):
    y, e = Y[j], E[j]; r = dict(tau=str(tau[j].date()), n=len(y), late=y.mean(), beyond=(e >= L).mean())
    for c, s in (("logloss", ""), ("auc", "_a")):
        for a in SM: p = g[f"{a}_{CH[c][j][a]}"].to_numpy(float); r[f"auc_{a}{s}"] = A(y, p); r[f"rec_{a}{s}"] = rec(y, p)
    for a in SM: p = g[f"{a}_{CH['logloss'][j][a]}"].to_numpy(float); r["sum_" + a] = p.sum(); r["bey_" + a] = p[e >= L].sum()
    for m, k in kap.items():
        for a in SM: r[f"nb{m:g}_{a}"] = 1000 * ((y - k) * (g[f"{a}_{CH['logloss'][j][a]}"].to_numpy(float) > threshold(j, a, k, CH["logloss"]))).mean()
    p = np.clip(g[f"W_{CH['logloss'][j]['W']}"].to_numpy(float), 1e-6, 1 - 1e-6); r["pred_loss"] = wauc(p, p, 1 - p) - wauc(settled(p, e), p, 1 - p); r["pB"] = p[e >= L].sum() / p.sum(); rows.append(r)
t = pd.DataFrame(rows); n = len(t); nb = int(np.ceil(n / BLOCK)); ix = (rng.integers(0, max(n - BLOCK, 0) + 1, (B, nb))[..., None] + np.arange(BLOCK)).reshape(B, -1)[:, :n] % n; out = []


def test(name, x, null=0.):
    x = np.asarray(x, float); v = x[ix].mean(1); q = np.quantile(v, [.025, .975, .05, .95]); out.append(dict(test=name, est=x.mean(), lo=q[0], hi=q[1], lo90=q[2], hi90=q[3], null=null, p=min(1., 2 * min((v <= null).mean(), (v >= null).mean()) + 1 / B)))


test("N1 AUC Full - Settled > 0", t.auc_W - t.auc_K); test("N2 AUC Full - Past > -0.01", t.auc_W - t.auc_M, -.01); test("N3 AUC cPast - cSettled > 0", t.auc_cM - t.auc_cK)
o = pd.DataFrame(out); p = o.p.to_numpy(); od = np.argsort(p); h = np.empty(3); h[od] = np.minimum(1, np.maximum.accumulate(p[od] * np.array([3, 2, 1]))); o["holm"] = h; o["verdict"] = np.where((o.holm < .05) & (o.est > o.null), "supported", np.where((o.holm < .05) & (o.est < o.null), "opposite", "undecided")); prim = o; out = []
test("M1 AUC Full - Past", t.auc_W - t.auc_M); test("M1 AUC Full - cPast", t.auc_W - t.auc_cM); test("M1 AUC Full - cSettled", t.auc_W - t.auc_cK); test("M2 N1 with AUC-chosen settings", t.auc_W_a - t.auc_K_a); test("M2 N3 with AUC-chosen settings", t.auc_cM_a - t.auc_cK_a)
test("M3 net benefit cPast - cSettled, cheap", t["nb0.5_cM"] - t["nb0.5_cK"]); test("M3 net benefit cPast - cSettled, costly", t.nb4_cM - t.nb4_cK); test("M3 cheap minus costly", t["nb0.5_cM"] - t["nb0.5_cK"] - t.nb4_cM + t.nb4_cK); test("M4 recall@10 Full - Settled", t.rec_W - t.rec_K); test("M4 recall@10 cPast - cSettled", t.rec_cM - t.rec_cK); test("M5 observed loss - predicted loss", t.auc_W - t.auc_K - t.pred_loss)
obs = (t.auc_W - t.auc_K).to_numpy(); pr = t.pred_loss.to_numpy(); rho = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]; v = np.array([rho(obs[i], pr[i]) for i in ix]); out.append(dict(test="M5 rank correlation, predicted and observed loss", est=rho(obs, pr), lo=np.nanquantile(v, .025), hi=np.nanquantile(v, .975)))
o = pd.concat([prim, pd.DataFrame(out)], ignore_index=True); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); print(f"decision dates {n}, cases {t.n.sum():,}, late {pi:.4f}, beyond {np.average(t.beyond, weights=t.n):.4f}, kappa {kap}"); print(o.round(4).to_string())
Yt = sum(y.sum() for y in Y); nbey = (t.beyond * t.n).sum(); print("level:", {a: round(t["sum_" + a].sum() / Yt, 3) for a in SM}); print("mean prediction beyond the window:", {a: round(t["bey_" + a].sum() / max(nbey, 1), 4) for a in SM}); print("yearly:\n", t.assign(year=t.tau.str[:4], loss=obs).groupby("year")[["pB", "pred_loss", "loss"]].mean().round(4).to_string())
if not (TEST or DEV):
    R = ROOT / "results/tuned"; s = "_all" if ALL else ""; o.to_csv(R / f"e40{s}_tests.csv", index=False); t.to_csv(R / f"e40{s}_by_tau.csv", index=False); pd.DataFrame([dict(tau=str(tau[j].date()), rule=c, **CH[c][j]) for c in CH for j in range(n)]).to_csv(R / f"e40{s}_choice.csv", index=False)
