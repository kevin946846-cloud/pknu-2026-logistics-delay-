"""E51(docs/plan_E50_split_window.md) 학습 창을 바꾼 분류기. 사용: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/185_windows.py <boston|boston2023|philly|dc|lade>
출력: outputs/e51/<data>__<tau>.parquet (data, tau, y, e, cK30_0..5, cM30_*, cK180_*, cM180_*(있으면 e47 에서), cK365_*, cM365_*; LaDe 는 48, 72)
"""

import glob, importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd

s = importlib.util.spec_from_file_location("s169", Path(__file__).parent / "169_clf_baselines.py")
B = importlib.util.module_from_spec(s)
s.loader.exec_module(B)
H, F = B.H, B.F
DST = F.OUT / "e51"
DST.mkdir(exist_ok=True)


def fit(X, S, lab, te, r, tag):
    i = 0
    for m in H.boosters(X[S].reset_index(drop=True), lab[S]):
        for k in H.TREES:
            r[f"{tag}_{i}"] = m.predict(X[te], num_iteration=k).astype("float32")
            i += 1


def run(f, g, X, T, e, C, te, wins, tau):
    t0 = time.time()
    y = np.where(np.isfinite(T), (T > e).astype(float), 1.0)
    assert len(g) == te.sum() and (g.y.to_numpy() == y[te]).all(), f
    lab = np.where(np.isfinite(T) & (T <= C), T > e, True).astype(float)
    r = {"data": g.data if "data" in g else "dc", "tau": g.tau, "y": g.y, "e": g.e}
    for L, smp in wins:
        w = (C > 0) & (C <= L)
        M = w & (e <= C)
        K = w & (M | (np.isfinite(T) & (T <= C)))
        for a, S in (("cK", K), ("cM", M)):
            if a in smp:
                fit(X, S, lab, te, r, f"{a}{L}")
                r[f"n_{a}{L}"] = int(S.sum())
    pd.DataFrame(r).to_parquet(f, index=False)
    print(f.name, f"{time.time() - t0:.0f}s", flush=True)


def one311(name, tau, ref, X, T, e, t, Cend):
    f = DST / B.fn(name, str(tau)[:10])
    if f.exists() or not ref.exists() or tau - pd.Timedelta(days=365) < t.min().normalize():
        return
    C = (tau - t).dt.total_seconds().to_numpy() / 86400
    te = ((t >= tau) & (t < tau + pd.Timedelta(days=7))).to_numpy() & (e < Cend)
    run(f, pd.read_parquet(ref), X, T, e, C, te, ((30, ("cK", "cM")), (180, ("cK",)), (365, ("cK", "cM"))), tau)


def main(name):
    if name == "dc":
        P = B.mod("p121", "121_dc311_prereg.py")
        d = P.load()
        X = P.features(d)
        T, e, a = d["T"].to_numpy(), d.e.to_numpy(), d.ADDDATE
        END = pd.concat([d.ADDDATE, d.RESOLUTIONDATE]).max().normalize()
        Cend = (END - a).dt.total_seconds().to_numpy() / 86400
        for tau in P.TAUS:
            one311("dc", tau, F.OUT / "e40" / f"{tau.date()}.parquet", X, T, e, a, Cend)
    elif name == "lade":
        lade = F._load("l46", "46_lade_deadline_hazard.py").lade
        for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
            d = lade.load_city(f0)
            city = d.city.iat[0]
            X = lade.features(d)
            T, e = d["T"].to_numpy(), d.e.to_numpy()
            for ref in sorted(glob.glob(f"outputs/e33/lade__*.parquet")):
                g = pd.read_parquet(ref, columns=["data", "tau", "y", "e"])
                tau = pd.Timestamp(g.tau.iat[0])
                f = DST / Path(ref).name
                if g.data.iat[0] != "lade_" + city or f.exists() or tau - pd.Timedelta(hours=72) < d.a.min().normalize():
                    continue
                te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
                run(
                    f,
                    g,
                    X,
                    T,
                    e,
                    (tau - d.a).dt.total_seconds().to_numpy() / 3600,
                    te,
                    ((48, ("cK", "cM")), (72, ("cK", "cM"))),
                    tau,
                )
    else:
        for tau, go in F.city311(name):
            q = dict(zip(go.__code__.co_freevars, [c.cell_contents for c in go.__closure__]))
            one311(
                name,
                pd.Timestamp(tau, tz=q["t"].dt.tz) if pd.Timestamp(tau).tzinfo is None else pd.Timestamp(tau),
                F.OUT / "e33" / B.fn(name, str(tau)),
                q["X"],
                q["T"],
                q["e"],
                q["t"],
                q["Cend"],
            )


if __name__ == "__main__":
    main(sys.argv[1])
