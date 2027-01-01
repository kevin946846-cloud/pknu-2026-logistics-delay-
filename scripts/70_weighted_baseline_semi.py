"""E5 반합성: 가중 K 분류기를 K·mature·C 조건부 가중·censored AFT·기한 상대 위험 모형과 비교 (docs/plan_E3_E8.md).

드리프트 없음 / 균일 δ = 2 / 지역 δ = 2, s = 1, 시드 5 × 판단 4. 생성기와 AFT 규칙은 55번과 같다.
분류기들은 68번 models_at 과 같은 코드(LightGBM, 반합성 설정 num_leaves 31)를 쓴다.

사용: python scripts/70_weighted_baseline_semi.py  →  outputs/e5_semi.csv
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = _load("u55", "55_semisynthetic_unified.py")
w68 = _load("w68", "68_weighted_baseline_real.py")
h57 = _load("h57", "57_deadline_hazard_all.py")
rq1, p34 = u.rq1, u.p34


def main(out=ROOT / "outputs/e5_semi.csv"):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    regions, _ = p34.pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    rows = pd.read_csv(out).to_dict("records") if Path(out).exists() else []
    done = {(r["drift"], r["seed"]) for r in rows}
    u.protocol()
    t0 = time.time()
    for drift, delta, mask in (("none", 1.0, None), ("uniform", 2.0, None), ("regional", 2.0, aff)):
        for seed in range(5):
            if (drift, seed) in done:
                continue
            rng = np.random.default_rng(seed)
            t0d = (rq1.T0 - pd.Timestamp("2018-01-01")).days
            dr = u.ramp(14.0)(t, t0d, delta)
            if mask is not None:
                dr = np.where(mask, dr, 1.0)
            T = np.exp(mu + np.log(dr) + rq1.SIGMA * rng.standard_normal(len(t)))
            e = promised.copy()
            y = (T > e).astype(int)
            for tau in rq1.TAUS:
                tau_d = (tau - pd.Timestamp("2018-01-01")).days
                win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
                te = (t >= tau_d) & (t < tau_d + 7)
                C = (tau_d - t).astype(float)
                closed = T <= C
                Xw = X[win].reset_index(drop=True)
                P, thm, info = w68.models_at(Xw, None, C[win], T[win], closed[win], e[win], X[te], e[te], leaves=31)
                lo = np.where(closed[win], T[win], C[win]).clip(min=0.01)
                hi = np.where(closed[win], T[win], np.inf)
                P["censored"] = rq1.aft_fit_predict(Xw, lo, hi, X[te], e[te], seed=seed)
                m, _ = h57.fit_dth(Xw, lo, closed[win], e[win], 1.0, 60)
                P["dth_dl"] = h57.late_prob(m, X[te], e[te], 1.0, 60)
                yt = y[te]
                for k, p in P.items():
                    rows.append(dict(drift=drift, delta=delta, seed=seed, tau=tau.date().isoformat(), model=k, **thm, **info,
                                     auc=roc_auc_score(yt, p), brier=brier_score_loss(yt, np.clip(p, 0, 1)),
                                     pcoc=float(p.mean() / yt.mean()), late_rate=float(yt.mean())))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{drift} seed={seed} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
