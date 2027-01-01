"""Philadelphia 상위 10% 의 구성(결과를 본 뒤 추가한 기술 통계) → results/followup/philly_top10.csv"""
import importlib.util,numpy as np,pandas as pd
s=importlib.util.spec_from_file_location("s","scripts/100_e15_summary.py");S=importlib.util.module_from_spec(s);s.loader.exec_module(S)
d=S.load()["philly"];q=[]
for t,g in d.groupby("tau"):
    k=int(np.ceil(len(g)*.1))
    for m in "WK": q.append(g.iloc[np.argsort(-g[m].to_numpy(),kind="stable")[:k]][["y","e"]].assign(m=m))
q=pd.concat(q);b=q.e>=90  # 모든 판단 시점의 상위 10% 건을 합산
r=pd.DataFrame({m:dict(beyond=b[q.m==m].mean(),prec=q.y[q.m==m].mean(),prec_b=q.y[(q.m==m)&b].mean(),prec_in=q.y[(q.m==m)&~b].mean()) for m in "WK"}).T;r.index.name="m"
r.to_csv("results/followup/philly_top10.csv");print(r)
