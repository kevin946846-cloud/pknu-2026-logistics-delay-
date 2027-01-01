"""Meituan: 시각(hour) 피처를 뺀 K·mature 분류기 (사후 점검, 탐색).

2시간 학습 창에서 hour 는 접수 시각 자체라, K 안의 최근 시각에는 기한 전에 끝난 정시 건만 있다(양성성 위반, 6.1절).
hour 를 빼면 K 의 수준·순위가 회복되는지 본다. 판단 시점·창·나머지 피처·설정은 68번과 같다.
사용: python scripts/77_meituan_nohour.py  →  outputs/e5_meituan_nohour.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("w68", str(HERE / "68_weighted_baseline_real.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
mt = w._load("m49", "49_meituan_prereg.py")
d = mt.load()
X = mt.features(d).drop(columns=["hour"])
T, e = d["T"].to_numpy(), d.e.to_numpy()
y = (T > e).astype(int)
rows = []
for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
    for h in range(10, 22):
        tau = day + pd.Timedelta(hours=h)
        te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
        yte = y[te]
        if yte.sum() < mt.MIN_CLASS or (1 - yte).sum() < mt.MIN_CLASS:
            continue
        C = (tau - d.a).dt.total_seconds().to_numpy() / 60
        closed = (d.p <= tau).to_numpy()
        win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
        known, mature = win & (closed | (e <= C)), win & (e <= C)
        lab = np.where(closed, T > e, True)
        for k, m in (("known_nohour", known), ("mature_nohour", mature)):
            p = w.fit_pred(X[m], lab[m].astype(int), X[te])
            rows.append(dict(tau=str(tau), model=k, auc=roc_auc_score(yte, p), brier=brier_score_loss(yte, p), pcoc=p.mean() / yte.mean()))
out = pd.DataFrame(rows)
out.to_csv(HERE.parent / "outputs/e5_meituan_nohour.csv", index=False)
print(out.groupby("model")[["auc", "brier", "pcoc"]].mean().round(4))
