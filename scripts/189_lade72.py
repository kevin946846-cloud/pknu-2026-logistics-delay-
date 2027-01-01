"""E52(docs/plan_E50_split_window.md) LaDe 위험 모형을 72시간 창으로 다시 학습한다.
사용: OMP_NUM_THREADS=1 PYTHONPATH=. python scripts/189_lade72.py <0|1>   (0, 1은 시점을 둘로 나눈 몫)
출력: outputs/e52/lade__<도시>_<시점>.parquet (data, tau, y, e, <W|K|M|D>_<설정 번호>)"""
import glob
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("s146", Path(__file__).parent / "146_tuned_main.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

WINDOW = 72.0
DST = H.F.OUT / "e52"
DST.mkdir(exist_ok=True)


def main(part):
    L = H.F._load("l46", "46_lade_deadline_hazard.py")
    lade, bins = L.lade, int(round(WINDOW / L.BIN))
    refs = sorted(glob.glob("outputs/e33/lade__*.parquet"))
    for path in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(path)
        city, X = d.city.iat[0], lade.features(d)
        lead, T, e = X["lead"].to_numpy(), d["T"].to_numpy(), d.e.to_numpy()
        for j, ref in enumerate(refs):
            out = DST / Path(ref).name
            if j % 2 != part or out.exists():
                continue
            g = pd.read_parquet(ref, columns=["data", "tau", "y", "e"])
            if g.data.iat[0] != "lade_" + city:
                continue
            start = time.time()
            tau = pd.Timestamp(g.tau.iat[0])
            test = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            assert np.allclose(e[test], g.e.to_numpy())
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            window = (C > 0) & (C <= WINDOW)
            closed = window & (d.p <= tau).to_numpy()
            dur = np.where(closed, T, C)
            samples = {"W": window, "K": window & (closed | (e <= C)), "M": window & (e <= C), "D": closed}
            r = {"data": g.data, "tau": g.tau, "y": g.y, "e": g.e}
            for name, S in samples.items():
                models = H.fit(X[S], dur[S], closed[S], e[S], L.BIN, bins, lead[S])
                for i, p in enumerate(H.late(models, X[test], e[test], L.BIN, bins, lead[test])):
                    r[f"{name}_{i}"] = p.astype("float32")
                r["n_" + name] = int(S.sum())
            pd.DataFrame(r).to_parquet(out, index=False)
            print(out.name, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
