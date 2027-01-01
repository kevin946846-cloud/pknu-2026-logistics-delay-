"""E34 접수 시각 주입(E12의 다시 하기). fixed/ 안에서 실행한다: python scripts/149_inject.py {boston|meituan} ; 출력 results/followup/e34_inject_<data>.csv"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
name = sys.argv[1]; want = set(pd.read_csv(f"results/followup/e20_{name}.csv").tau.astype(str)); out = []
for tau, go in (F.meituan() if name == "meituan" else F.city311(name)):
    if tau not in want: continue
    X, dur, cl, e, win, C, te, y, BIN, MAXB = go(); Z = X.assign(clock=-C); r = dict(data=name, tau=tau)
    for v, V in (("0", X), ("1", Z)):
        for nm, S in (("W", win), ("D", cl)):
            m, _ = F.h.fit_dth(V[S].reset_index(drop=True), dur[S], cl[S], e[S], BIN, MAXB); p = F.h.late_prob(m, V[te], e[te], BIN, MAXB); r[f"auc{v}_{nm}"] = A(y[te], p); r[f"lvl{v}_{nm}"] = p.mean() / y[te].mean()
    out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e34_inject_{name}.csv", index=False); print(tau, flush=True)
