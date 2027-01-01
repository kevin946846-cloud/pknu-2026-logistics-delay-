"""E47(docs/plan_E47_simple_alternatives.md) 기한 경과 분류기를 180일 창으로 학습. 사용: OMP_NUM_THREADS=1 python scripts/181_simple_alternatives.py <boston|boston2023|philly|dc>
출력: outputs/e47/<data>__<tau>.parquet (y, e, cM180_0..5)"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s169", Path(__file__).parent / "169_clf_baselines.py"); B = importlib.util.module_from_spec(s); s.loader.exec_module(B)
H, F = B.H, B.F; DST = F.OUT / "e47"; DST.mkdir(exist_ok=True); D = lambda n: pd.Timedelta(days=n)


def run(name, tau, ref, X, T, e, t, Cend):
    f = DST / B.fn(name, str(tau)[:10])
    if f.exists() or not ref.exists() or tau - D(180) < t.min().normalize(): return
    t0 = time.time(); g = pd.read_parquet(ref); C = (tau - t).dt.total_seconds().to_numpy() / 86400; win = ((t >= tau - D(180)) & (t < tau)).to_numpy(); M = win & (e <= C); te = ((t >= tau) & (t < tau + D(7))).to_numpy() & (e < Cend)
    y = np.where(np.isfinite(T), (T > e).astype(float), 1.); assert len(g) == te.sum() and (g.y.to_numpy() == y[te]).all() and np.allclose(g.e, e[te]), tau
    lab = np.where(np.isfinite(T) & (T <= C), T > e, True).astype(float); r = {"tau": g.tau, "y": g.y, "e": g.e, "n180": int(M.sum())}; i = 0
    for m in H.boosters(X[M].reset_index(drop=True), lab[M]):
        for k in H.TREES: r[f"cM180_{i}"] = m.predict(X[te], num_iteration=k).astype("float32"); i += 1
    pd.DataFrame(r).to_parquet(f, index=False); print(name, str(tau)[:10], M.sum(), f"{time.time() - t0:.0f}s", flush=True)


def main(name):
    if name == "dc":
        P = B.mod("p121", "121_dc311_prereg.py"); d = P.load(); X = P.features(d); T, e, a = d["T"].to_numpy(), d.e.to_numpy(), d.ADDDATE; END = pd.concat([d.ADDDATE, d.RESOLUTIONDATE]).max().normalize(); Cend = (END - a).dt.total_seconds().to_numpy() / 86400
        for tau in P.TAUS: run("dc", tau, F.OUT / "e40" / f"{tau.date()}.parquet", X, T, e, a, Cend)
    else:
        for tau, go in F.city311(name): q = dict(zip(go.__code__.co_freevars, [c.cell_contents for c in go.__closure__])); run(name, pd.Timestamp(tau, tz=q["t"].dt.tz) if pd.Timestamp(tau).tzinfo is None else pd.Timestamp(tau), F.OUT / "e33" / B.fn(name, str(tau)), q["X"], q["T"], q["e"], q["t"], q["Cend"])


if __name__ == "__main__": main(sys.argv[1])
