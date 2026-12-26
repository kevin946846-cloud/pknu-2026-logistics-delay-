"""E23 가설 판정(docs/preregistration_E23_dc311.md 4절) → results/followup/e23_tests.csv, e23_by_tau.csv. SELFTEST=1 이면 가짜 자료의 결과를 읽고 저장하지 않는다."""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[1]; TEST, ALL = os.environ.get("SELFTEST") == "1", os.environ.get("ALL") == "1"; L, BLOCK, B = 90, 7, 4000; rng = np.random.default_rng(20261226)
rec = lambda y, p: y[np.argsort(-p, kind="stable")[:int(np.ceil(len(y) * .1))]].sum() / y.sum()
rows, bey = [], []
for f in sorted(glob.glob(str(ROOT / "outputs" / ("e23_selftest" if TEST else "e23_all" if ALL else "e23") / "*.parquet"))):
    d = pd.read_parquet(f); y = d.y.to_numpy(); M = ["Full", "Settled", "Past", "cSettled", "cPast"]
    r = dict(tau=d.tau.iat[0], n=len(d), late=y.mean(), beyond=(d.e >= L).mean(), **{"auc_" + k: A(y, d[k]) for k in M}, **{"rec_" + k: rec(y, d[k].to_numpy()) for k in M}, **{"lvl_" + k: d[k].mean() / y.mean() for k in M})
    i = d[d.e < L]; r.update({"in_" + k: A(i.y, i[k]) if i.y.nunique() == 2 else np.nan for k in M[:3]}); rows.append(r); bey.append(d[d.e >= L][["y", "Full", "Settled", "Past"]])
t = pd.DataFrame(rows); n = len(t); k = int(np.ceil(n / BLOCK)); ix = (rng.integers(0, max(n - BLOCK, 0) + 1, (B, k))[..., None] + np.arange(BLOCK)).reshape(B, -1)[:, :n] % n; out = []
def test(name, x):
    x = np.asarray(x, float); v = np.nanmean(x[ix], 1); lo, hi, l9, h9 = np.nanquantile(v, [.025, .975, .05, .95]); p = min(1., 2 * min((v <= 0).mean(), (v >= 0).mean()) + 1 / B); out.append(dict(test=name, est=np.nanmean(x), lo=lo, hi=hi, lo90=l9, hi90=h9, p=p))
test("P1 AUC Full - Settled", t.auc_Full - t.auc_Settled); test("P2 AUC Full - Past", t.auc_Full - t.auc_Past)
test("S1 AUC Past - Settled", t.auc_Past - t.auc_Settled); test("S2 AUC Full - Past, e < L", t.in_Full - t.in_Past); test("S3 recall@10 Full - Settled", t.rec_Full - t.rec_Settled)
test("S4 AUC classifier Past - Settled", t.auc_cPast - t.auc_cSettled); test("S5 level Past - Settled", t.lvl_Past - t.lvl_Settled)
o = pd.DataFrame(out); p = o.p[:2].to_numpy(); od = np.argsort(p); h = np.empty(2); h[od[0]] = min(1, 2 * p[od[0]]); h[od[1]] = max(h[od[0]], p[od[1]]); o["holm_primary"] = np.r_[h, [np.nan] * (len(o) - 2)]
b = pd.concat(bey); print(f"decision dates {n}, beyond-window cases {len(b):,}, Settled mean prediction there {b.Settled.mean():.5f} (P3 기준 0.005 이하)"); print(o.round(4).to_string())
if not TEST: o.to_csv(ROOT / "results/followup" / f"e23{'_all' if ALL else ''}_tests.csv", index=False); t.to_csv(ROOT / "results/followup" / f"e23{'_all' if ALL else ''}_by_tau.csv", index=False)
