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
import sys
OUT = ROOT / "outputs/pred_lade_dth_dl.parquet"


def main(cities=None):
    """cities 를 주면(파일 이름의 도시 코드, 예: cq hz) 그 도시만 outputs/pred_lade_dth_dl_<코드>.parquet 에 쓴다(병렬 실행용).
    인자 없이 실행하면 도시별 파일과 기존 파일을 합쳐 OUT 을 만든다."""
    if cities is None:
        fs = [OUT] if OUT.exists() else []
        fs += sorted(OUT.parent.glob("pred_lade_dth_dl_*.parquet"))
        # 같은 (data, tau) 가 여러 파일에 있으면 첫 파일의 묶음만 쓴다(행 단위 중복 제거는 같은 값을 가진 다른 건까지 지운다)
        seen, keep = set(), []
        for f in fs:
            q = pd.read_parquet(f)
            for key, g in q.groupby(["data", "tau"], sort=False):
                if key not in seen:
                    seen.add(key)
                    keep.append(g)
        allp = pd.concat(keep, ignore_index=True)
        allp.to_parquet(OUT, index=False)
        print(allp.groupby("data").tau.nunique())
        return
    out = OUT.parent / f"pred_lade_dth_dl_{'_'.join(cities)}.parquet"
    prev = [pd.read_parquet(f) for f in [OUT, out] if f.exists()]
    done = set()
    for q in prev:
        done |= {(r.data, r.tau) for r in q[["data", "tau"]].drop_duplicates().itertuples()}
    parts = [pd.read_parquet(out)] if out.exists() else []
    rows, t0 = [], time.time()
    files = sorted(glob.glob(str(ROOT / "data/external/lade/pickup_*.parquet")))
    files = [f for f in files if any(f"pickup_{c}-" in f for c in cities)]
    for f in files:
        d = lade.load_city(f)
        X = lade.features(d)
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        lead = X["lead"].to_numpy()
        y = (T > e).astype(int)
        city = d.city.iat[0]
        k_elig = -1
        for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
            tau = day + pd.Timedelta(hours=12)
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            yte = y[te]
            if yte.sum() < 5 or (1 - yte).sum() < 5:
                continue
            k_elig += 1
            # 계산 시간 때문에 도시마다 판단 시점을 시간 순서로 세어 4번째마다만 쓴다(결과 전 규칙, docs/plan_E3_E8.md)
            if k_elig % 4 != 0 or ("lade_" + city, str(tau)) in done:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            dur = np.where(closed[win], T[win], C[win])
            m1 = h.fit_dth(X[win], dur, closed[win], e[win], lead[win], rel=True)
            p = np.exp(h.log_surv(m1, X[te], e[te], e[te], lead[te], rel=True))
            parts.append(pd.DataFrame({"data": "lade_" + city, "tau": str(tau), "y": yte, "e": e[te], "dth_dl": p}))
            pd.concat(parts).to_parquet(out, index=False)
            rows.append(dict(city=city, tau=str(tau), auc=roc_auc_score(yte, p)))
            print(f"{city} {tau} auc={rows[-1]['auc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / f"outputs/lade_dth_dl_check_{'_'.join(cities)}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
