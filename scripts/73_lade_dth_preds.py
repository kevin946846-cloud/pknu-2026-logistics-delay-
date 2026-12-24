"""LaDe 기한 상대 위험 모형(46번 dth_dl)의 건별 예측 저장 (E8, Table 9 의 n/a 보충).

46번과 같은 판단 시점·학습 창·피처·모형으로 dth_dl 만 다시 맞추고, 테스트 건별 예측을 저장한다.
사용: python scripts/73_lade_dth_preds.py  →  outputs/pred_lade_dth_dl.parquet, outputs/lade_dth_dl_check.csv
"""
import glob
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("h46", str(HERE / "46_lade_deadline_hazard.py"))
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
lade = h.lade
OUT = ROOT / "outputs/pred_lade_dth_dl.parquet"


def main():
    parts = [pd.read_parquet(OUT)] if OUT.exists() else []
    done = {(r.data, r.tau) for r in parts[0][["data", "tau"]].drop_duplicates().itertuples()} if parts else set()
    rows, t0 = [], time.time()
    for f in sorted(glob.glob(str(ROOT / "data/external/lade/pickup_*.parquet"))):
        d = lade.load_city(f)
        X = lade.features(d)
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        lead = X["lead"].to_numpy()
        y = (T > e).astype(int)
        city = d.city.iat[0]
        for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
            tau = day + pd.Timedelta(hours=12)
            if ("lade_" + city, str(tau)) in done:
                continue
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            yte = y[te]
            if yte.sum() < 5 or (1 - yte).sum() < 5:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            dur = np.where(closed[win], T[win], C[win])
            m1 = h.fit_dth(X[win], dur, closed[win], e[win], lead[win], rel=True)
            p = np.exp(h.log_surv(m1, X[te], e[te], e[te], lead[te], rel=True))
            parts.append(pd.DataFrame({"data": "lade_" + city, "tau": str(tau), "y": yte, "e": e[te], "dth_dl": p}))
            pd.concat(parts).to_parquet(OUT, index=False)
            rows.append(dict(city=city, tau=str(tau), auc=roc_auc_score(yte, p)))
            print(f"{city} {tau} auc={rows[-1]['auc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "outputs/lade_dth_dl_check.csv", index=False)


if __name__ == "__main__":
    main()
