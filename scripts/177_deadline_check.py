"""E44(docs/plan_E44_deadline_revision.md). 표준 기한에서 벗어난 건을 학습과 평가에서 뺀다.
사용: python scripts/177_deadline_check.py dc [0|1]                       → outputs/e44/<tau>.parquet (165번의 계산 그대로)
      (cd fixed; TUNE_CFG=<설정> python scripts/177_deadline_check.py {boston|boston2023|philly})   → results/followup/e44_<자료>.csv"""
import importlib.util, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score as A
HERE = Path(__file__).resolve().parent


def mod(n, f): s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


U, name = mod("m176", "176_deadline_rule.py"), sys.argv[1]
if name == "dc":
    R = mod("m165", "165_dc311_current_rule.py"); l0 = R.P.load
    def load(): d = l0(); return d[U.keep(d.SERVICECODEDESCRIPTION, d.ADDDATE, d.e, R.P.TZ)].reset_index(drop=True)
    R.P.load, R.DST = load, R.P.OUT / "e44"
    if len(sys.argv) > 2: R.P.TAUS = R.P.TAUS[int(sys.argv[2])::2]
    R.main()
else:
    F = mod("s98", "98_full_decomp.py"); d, k, a, tz = U.load(name); q = U.keep(d[k], d[a], d.e, tz if d[a].dt.tz is not None else None); out = []
    for tau, go in F.city311(name):
        X, dur, cl, e, win, C, te, y, BIN, MAXB = go(); assert len(X) == len(q); te = te & q; win = win & q; r = dict(data=name, tau=tau, n=int(te.sum()), late=y[te].mean())
        if min(y[te].sum(), (1 - y[te]).sum()) < 5: continue
        for nm, m in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
            b, _ = F.h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB); p = F.h.late_prob(b, X[te], e[te], BIN, MAXB); r["auc_" + nm] = A(y[te], p); r["mean_" + nm] = p.mean()
        out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e44_{name}.csv", index=False); print(r, flush=True)
