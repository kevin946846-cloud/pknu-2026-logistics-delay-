"""Boston 2018~2022 건별 예측 합치기: 40번(censored, arrived, known)과 57번(dth_dl)의 예측을 판단 시점별로 붙인다.
사용: python scripts/134_merge_boston_preds.py [출력 경로]  → outputs/pred_all_boston.parquet"""
import sys
import pandas as pd
c = pd.read_parquet("outputs/pred_boston.parquet"); b = pd.read_parquet("outputs/pred_dth_boston.parquet"); out = []
for d in (c, b): d["tau"] = d.tau.astype(str)
for tau, g in b.groupby("tau", sort=True):
    v = c[c.tau == tau]; assert len(v) == len(g) and (v.y.to_numpy() == g.y.to_numpy()).all(), tau
    out.append(v.assign(data="boston", dth_dl=g.dth_dl.to_numpy()))
pd.concat(out, ignore_index=True).to_parquet(sys.argv[1] if len(sys.argv) > 1 else "outputs/pred_all_boston.parquet", index=False)
