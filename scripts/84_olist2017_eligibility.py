"""E9 등록 전 적격성 확인: Olist 2017. 라벨(지연 여부)과 모형 성능은 계산하지 않는다.

출력: 판단 시점별 학습 창·테스트 주문 수, 약속 길이 e 의 분포, 결측률. → outputs/olist2017_eligibility.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m85", str(HERE / "85_olist2017_prereg.py"))
m85 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m85)

df = m85.load()
ap, pu = df.order_approved_at, df.order_purchase_timestamp
print(f"orders {len(df):,}; purchase {pu.min()} ~ {pu.max()}")
print("e (days) quantiles:", np.round(df.e.quantile([.05, .25, .5, .75, .95]).to_numpy(), 1))
rows = []
for tau in pd.date_range("2017-04-03", "2017-12-25", freq="W-MON"):
    win = (ap >= tau - pd.Timedelta(days=90)) & (ap < tau)
    te = (pu >= tau) & (pu < tau + pd.Timedelta(days=7))
    rows.append(dict(tau=tau.date().isoformat(), n_window=int(win.sum()), n_test=int(te.sum()),
                     median_e_test=float(df.e[te].median())))
r = pd.DataFrame(rows)
r.to_csv(HERE.parent / "outputs/olist2017_eligibility.csv", index=False)
print(r.to_string(index=False))
print("median e / window 90 days =", round(df.e.median() / 90, 3))
