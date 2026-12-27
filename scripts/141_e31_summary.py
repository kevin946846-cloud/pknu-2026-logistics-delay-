"""E31 요약 → results/followup/e31_rates.csv, e31_eval.csv"""
import importlib.util
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
R = "results/followup"; e20 = pd.read_csv(f"{R}/e20_summary.csv").set_index("set"); rows = []
for n in m.BLOCK:
    t = pd.read_csv(f"{R}/e31_rates_{n}.csv"); t = t[t.tau.astype(str).isin(set(pd.read_csv(f"{R}/e20_{n}.csv").tau.astype(str)))]; k0 = set(pd.read_csv("results/tuned/main/e15_by_tau.csv").query("set == @n").tau.astype(str).str[:10]); t = t[t.tau.astype(str).str[:10].isin(k0)] if n == "olist2018" else t; k = t[["a_K", "b_Kw", "c_M", "d_Mw", "e_all"]].mean()
    rows.append(dict(set=n, n_tau=len(t), **(100 * k), closed=(k.b_Kw - k.a_K) / (k.e_all - k.a_K), ess_share=(t.ess / t.nK).mean(), emp_ratio=k.b_Kw / k.a_K, model_ratio=e20.loc[n].lvl_Kw / e20.loc[n].lvl_K))
r = pd.DataFrame(rows); r.to_csv(f"{R}/e31_rates.csv", index=False); print(r.round(3).to_string())
rng = np.random.default_rng(m.SEED); rows = []
for n in ("boston", "boston2023", "philly"):
    t = pd.read_csv(f"{R}/e31_eval_{n}.csv"); u = t.dropna(subset=["auc1_W"]); o = dict(set=n, n=t.n.sum(), drop=t["drop"].sum(), taus_hit=int((t["drop"] > 0).sum()), n_tau=len(t), kept=len(u))
    for a, b in (("W", "K"), ("W", "M")):
        for v in "01":
            z = t if v == "0" else u; est, lo, hi, l90, h90, *_ = m.ci(z.assign(data=n, x=z[f"auc{v}_{a}"] - z[f"auc{v}_{b}"]), "x", m.BLOCK[n], rng); o[f"{a}{b}_{v}"] = f"{est:+.4f} [{lo:+.4f}, {hi:+.4f}] eq={l90 > -.01 and h90 < .01}"
    rows.append(o)
r = pd.DataFrame(rows); r.to_csv(f"{R}/e31_eval.csv", index=False); print(r.T.to_string())
