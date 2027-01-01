"""AFT 척도 규칙(완료 건 log 소요시간 표준편차의 0.5배)의 경험적 점검 (사전 등록 외).

AFT 척도는 x 를 준 조건부 잔차의 표준편차다. 판단 시점마다 학습 창의 완료 건으로
log T 를 LightGBM 회귀로 2겹 교차 적합해 표본 밖 잔차 표준편차를 구하고, 규칙 값(0.5 × 주변 표준편차)과 비교한다.
완료 건만 쓰므로 진행 중 건이 빠진 만큼 잔차 표준편차는 과소 추정 쪽으로 치우친다(참고값).

사용: python scripts/58_scale_rule_check.py  →  outputs/scale_rule_check.csv
"""
import glob
import importlib.util
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def resid_sd(X, logT, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, len(logT))
    r = np.empty(len(logT))
    for f in (0, 1):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed,
                              n_jobs=1)
        m.fit(X[fold != f], logT[fold != f])
        r[fold == f] = logT[fold == f] - m.predict(X[fold == f])
    return float(np.std(r))


def row(data, tau, X, logT):
    sd = float(np.std(logT))
    return dict(data=data, tau=str(tau), n=len(logT), marginal_sd=sd, rule=0.5 * sd, resid_sd=resid_sd(X, logT))


def main():
    rows = []
    b = _load("b40", "40_boston311.py")
    d = b.load()
    X = b.features(d)
    T = d["T"].to_numpy()
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="6MS"):
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        cb = win & np.isfinite(T) & (T <= C)
        rows.append(row("boston", tau.date(), X[cb], np.log(np.clip(T[cb], 1e-3, None))))
        print(rows[-1], flush=True)
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d)
    T = d["T"].to_numpy()
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for h in (11, 18):
            tau = day + pd.Timedelta(hours=h)
            win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
            cb = win & (d.p <= tau).to_numpy()
            rows.append(row("meituan", tau, X[cb], np.log(T[cb])))
            print(rows[-1], flush=True)
    lx = _load("lx", "43_lade_explore.py")
    lade = lx.lade
    for f in sorted(glob.glob(str(HERE.parent / "data/external/lade" / "pickup_*.parquet"))):
        d = lade.load_city(f)
        X = lade.features(d)
        T = d["T"].to_numpy()
        for day in pd.date_range("2022-06-01", "2022-10-01", freq="MS"):
            tau = day + pd.Timedelta(hours=12)
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            cb = win & (d.p <= tau).to_numpy()
            if cb.sum() < 500:
                continue
            rows.append(row("lade_" + str(d.city.iat[0]), tau, X[cb], np.log(np.clip(T[cb], 1e-3, None))))
            print(rows[-1], flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "scale_rule_check.csv", index=False)
    s["dom"] = s.data.str.split("_").str[0]
    print(s.groupby("dom")[["marginal_sd", "rule", "resid_sd"]].median().round(3))


if __name__ == "__main__":
    main()
