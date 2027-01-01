"""E32 요약 → results/followup/e32_summary.csv. 주 설정(e15)의 같은 시점 값과 나란히 둔다."""
import importlib.util, os
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
R = "results/followup"; rng = np.random.default_rng(m.SEED); b0 = pd.read_csv(f"{R}/e15_by_tau.csv"); b0["tau"] = b0.tau.astype(str); rows = []
for n in m.BLOCK:
    f = f"{R}/e32_{n}.csv"
    if not os.path.exists(f): continue
    t = pd.read_csv(f); t["tau"] = t.tau.astype(str); t["city"] = t.data if n == "lade" else n
    q = b0[b0["set"] == n].copy()
    if n == "lade": q["city"] = q.data.str.replace("lade_", "", regex=False)
    else: q["city"] = n
    z = t.merge(q[["city", "tau"] + [f"{a}_{k}" for a in ("auc", "pcoc", "brier") for k in "WKM"]], on=["city", "tau"], suffixes=("", "0")); o = dict(set=n, n_tau=len(t), matched=len(z))
    for k in ("W", "K", "Kw", "M", "cK", "cKw", "cM"): o["auc_" + k] = t["auc_" + k].mean(); o["lvl_" + k] = t["lvl_" + k].mean(); o["br_" + k] = t["br_" + k].mean()
    for k in "WKM": o["base_auc_" + k] = z[f"auc_{k}0"].mean(); o["base_lvl_" + k] = z["pcoc_" + k].mean(); o["base_br_" + k] = z["brier_" + k].mean()
    bl = 2 if n == "lade" else 3
    C = lambda x: "{:+.4f} [{:+.4f}, {:+.4f}] | 90% [{:+.4f}, {:+.4f}]".format(*m.ci(z.assign(data=z.city, x=x), "x", bl, rng)[:5])
    for a, b in (("W", "K"), ("W", "M"), ("Kw", "K"), ("W", "Kw"), ("M", "Kw"), ("cKw", "cK"), ("cKw", "cM"), ("W", "cM"), ("W", "cKw")): o[f"d_{a}-{b}"] = C(z["auc_" + a] - z["auc_" + b])
    o["d_base_W-K"] = C(z.auc_W0 - z.auc_K0); o["d_W-baseW"] = C(z.auc_W - z.auc_W0); o["d_K-baseK"] = C(z.auc_K - z.auc_K0); o["br_W-K"] = C(z.br_W - z.br_K); o["br_cKw-cK"] = C(z.br_cKw - z.br_cK)
    rows.append(o)
r = pd.DataFrame(rows); r.to_csv(f"{R}/e32_summary.csv", index=False)
print(r.set_index("set").T.to_string(float_format=lambda v: f"{v:.3f}"))
