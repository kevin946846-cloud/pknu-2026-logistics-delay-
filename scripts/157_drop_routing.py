"""E36-3(docs/plan_E36_review2.md). fixed/ 에서 TUNE_CFG 를 주고 실행: python scripts/157_drop_routing.py {boston|boston2023|philly}"""
import importlib.util, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
name, out = sys.argv[1], []
DROP = ["agency_responsible"] if name == "philly" else ["department", "queue", "subject"]
base = pd.read_csv(f"results/followup/e20_{name}.csv"); want = set(base.tau.astype(str))
for tau, go in F.city311(name):
    if str(tau) not in want and "all" not in sys.argv: continue
    X, dur, cl, e, win, C, te, y, BIN, MAXB = go(); Z = X.drop(columns=DROP); r = dict(data=name, tau=tau, n=int(te.sum()), late=y[te].mean())
    for nm, m in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
        for tag, V in (("", X), ("_d", Z)):
            if tag == "" : continue
            mod, _ = F.h.fit_dth(V[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB); p = F.h.late_prob(mod, V[te], e[te], BIN, MAXB); r["auc_" + nm + tag] = A(y[te], p); r["mean_" + nm + tag] = p.mean()
    out.append(r); pd.DataFrame(out).to_csv(f"results/followup/{'e38_routing_all' if 'all' in sys.argv else 'e36_routing'}_{name}.csv", index=False); print(r, flush=True)
